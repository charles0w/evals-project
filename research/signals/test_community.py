"""Batch 2: six community-sweep signals, S1..S6 (rules: ../PROTOCOL-batch2.md, ../PROTOCOL.md).

Run: SIGNAL_OUT_DIR=<dir with panel.npz and events.parquet> python test_community.py
Prints a table and writes ../results/community.json.

Each signal function adds its own columns to the shared event frame and returns its spec:
label per horizon, regressors, primary coefficient, sign, and the reading chosen wherever the
protocol left room. Those readings were written down before any result was computed.

Common to all: prior-91-day percentile ranks among universe events, taken over the full
universe and not re-ranked inside the bot72 or ex-Technology cuts. Every score uses data
through the close of d+1 at the latest; entry is the open of d+2 or later.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core as k

k.HURDLE = 2.9                       # batch 2 hurdle; core.py defaults to batch 1's 2.8
RESULTS = Path(__file__).resolve().parent.parent / "results" / "community.json"
MIN_BOT72 = 30                       # bot72 has about 70 events a quarter, below the usual 100


def _tr(P, a, z, n):
    """Total return from close of session a to close of session z; NaN if out of range."""
    ok = (a >= 0) & (z < len(P["dates"]))
    a_, z_ = np.where(ok, a, 0), np.where(ok, z, 0)
    r = P["TRC"][z_, n] / P["TRC"][a_, n] - 1
    return np.where(ok & np.isfinite(r), r, np.nan)


def s1_late_hold(P, ev, e):
    """S1: SUE pays after day 5, not inside it. SUE rank on the return from open d+7 to close d+21."""
    t, n, b = e.t.to_numpy(), e.n.to_numpy(), e.beta.to_numpy()
    for H in (5, 10, 15, 20, 60):
        e[f"s1_y{H}"] = k.fwd(P, t, n, H, entry=7, beta=b)
    return dict(
        name="SUE, late hold (d+7 to d+21)", sign="positive", y="s1_y15", xs=["sue_r"], primary="sue_r",
        horizons={H: f"s1_y{H}" for H in k.HORIZONS},
        extra={"inside_window_d2_d6": ("y5", ["sue_r"], "sue_r")},
        choices=["Open of d+7 to close of d+21 is 15 sessions; same beta-times-SPY adjustment as the standard label",
                 "No controls: the spec names only the SUE rank",
                 "Horizons 5/10/20/60 keep the d+7 entry and hold H sessions; the verdict uses 15"])


def s2_run_fade(P, ev, e):
    """S2: past winners fade right after earnings. Rank of the 252-to-6-day run-up on y5."""
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["run"] = _tr(P, t - 252, t - 6, n) - _tr(P, t - 252, t - 6, P["spy"])
    e["run_r"] = k.prior_rank(e, "run")
    return dict(
        name="Pre-earnings run-up fades", sign="negative", y="y5", xs=["run_r", "sue_r", "ear_r"], primary="run_r",
        horizons={H: f"y{H}" for H in k.HORIZONS}, extra={},
        choices=["RUN = total return from the close of d-252 to the close of d-6, minus SPY's total return "
                 "over the same window (no beta)"])


def s3_near_high(P, ev, e):
    """S3: good news drifts more near the 52-week high. SUE rank x NEAR rank on y20."""
    C = pd.DataFrame(P["C"])
    hi = C.rolling(252, min_periods=200).max().to_numpy()
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["near"] = np.where(t >= 1, P["C"][t - 1, n] / hi[t - 1, n], np.nan)
    e["near_r"] = k.prior_rank(e, "near")
    e["sue_x_near"] = e.sue_r * e.near_r
    return dict(
        name="SUE x nearness to 52-week high", sign="positive", y="y20",
        xs=["sue_x_near", "sue_r", "near_r"], primary="sue_x_near",
        horizons={H: f"y{H}" for H in k.HORIZONS}, extra={},
        choices=["'Previous 252 sessions' counted back from d: sessions d-252 to d-1, so NEAR is at most 1",
                 "Split-adjusted closes without dividends; at least 200 of the 252 closes required"])


def s4_prev_reversal(P, ev, e):
    """S4: last quarter's best reactors do worse this quarter. Rank of the previous EAR on y10."""
    a = ev.sort_values(["symbol", "qe"]).copy()
    a["beta"] = k.event_beta(P, a.t.to_numpy(), a.n.to_numpy())
    a = k.add_ear(P, a)
    g = a.groupby("symbol", sort=False)
    gap = (a.qe - g.qe.shift(1)).dt.days
    ok = gap.between(60, 120) & (g.t.shift(1) + 1 < a.t)
    a["prev_ear"] = g.ear.shift(1).where(ok)
    key = pd.MultiIndex.from_frame(e[["symbol", "qe"]])
    e["prev_ear"] = a.set_index(["symbol", "qe"]).prev_ear.reindex(key).to_numpy()
    e["prev_ear_r"] = k.prior_rank(e, "prev_ear")
    return dict(
        name="Previous-quarter reaction reverses", sign="negative", y="y10", xs=["prev_ear_r", "sue_r"],
        primary="prev_ear_r", horizons={H: f"y{H}" for H in k.HORIZONS}, extra={},
        choices=["Previous announcement = same firm's event for the quarter ending 60 to 120 days earlier; "
                 "if that quarter is missing from the data the event is dropped, not matched to an older one",
                 "The previous event need not have been in the universe; its EAR uses its own beta"])


def s5_crowded_day(P, ev, e):
    """S5: drift is stronger when many firms report at once. SUE rank x NRANK on y20."""
    e["n_ann"] = e.t.map(ev.groupby("t").size()).astype(float)      # every row of events.parquet
    e["n_r"] = k.prior_rank(e, "n_ann")
    e["sue_x_n"] = e.sue_r * e.n_r
    return dict(
        name="SUE x crowded announcement day", sign="positive", y="y20", xs=["sue_x_n", "sue_r", "n_r"],
        primary="sue_x_n", horizons={H: f"y{H}" for H in k.HORIZONS}, extra={},
        choices=["Count = all events.parquet rows on session t, members or not",
                 "NRANK follows the batch rule: percentile against universe announcements in the prior 91 "
                 "calendar days, so it is weighted by event, not by session"])


def s6_overnight(P, ev, e):
    """S6: the drift arrives overnight, not intraday. SUE rank on summed (overnight - intraday)."""
    s = P["spy"]
    prev = np.vstack([np.full((1, P["TRC"].shape[1]), np.nan), P["TRC"][:-1]])
    on, day = P["TRO"] / prev - 1, P["TRC"] / P["TRO"] - 1
    on, day = on - on[:, [s]], day - day[:, [s]]
    t, n, T = e.t.to_numpy(), e.n.to_numpy(), len(P["dates"])

    def total(M, lo, hi):
        ok, out = t + hi < T, np.zeros(len(t))
        for j in range(lo, hi + 1):
            out += M[np.where(ok, t + j, 0), n]
        return np.where(ok, out, np.nan)

    for H in k.HORIZONS:
        e[f"s6_on{H}"], e[f"s6_day{H}"] = total(on, 2, H + 1), total(day, 2, H + 1)
        e[f"s6_y{H}"] = e[f"s6_on{H}"] - e[f"s6_day{H}"]
    e["s6_skip"] = total(on, 3, 6) - total(day, 3, 6)
    return dict(
        name="SUE, overnight minus intraday", sign="positive", y="s6_y5", xs=["sue_r"], primary="sue_r",
        horizons={H: f"s6_y{H}" for H in k.HORIZONS},
        extra={"overnight_leg": ("s6_on5", ["sue_r"], "sue_r"), "intraday_leg": ("s6_day5", ["sue_r"], "sue_r"),
               "sessions_d3_to_d6_only": ("s6_skip", ["sue_r"], "sue_r")},
        choices=["Overnight of session s = close of s-1 to open of s, so the first one (close d+1 to open d+2) "
                 "comes before the standard entry; the d+3 to d+6 version is reported beside it",
                 "SPY's overnight and intraday returns are subtracted one for one, with no beta",
                 "Dividends fall in the overnight leg; horizon H sums sessions d+2 to d+1+H"])


SIGNALS = {"S1_LATE_HOLD": s1_late_hold, "S2_RUN_FADE": s2_run_fade, "S3_NEAR_HIGH": s3_near_high,
           "S4_PREV_REVERSAL": s4_prev_reversal, "S5_CROWDED_DAY": s5_crowded_day, "S6_OVERNIGHT": s6_overnight}


def fit(df, y, xs, primary, min_n=100, all_coefs=False):
    """Unrounded Fama-MacBeth result in both samples: {sample: {coef, t, periods, n}}."""
    out = {}
    for name, span in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        d = k.between(df, span)
        b = k.fama_macbeth(d, y, xs, "q", min_n)
        stat = {x: k.nw_t(b[x]) if len(b) else (np.nan, np.nan, 0) for x in xs}
        used = d[["q", y, *xs]].dropna()
        m, t, T = stat[primary]
        out[name] = dict(coef=m, t=t, periods=T, n=int(used.q.isin(b.index).sum()))
        if all_coefs:
            out[name]["controls"] = {x: dict(coef=v[0], t=v[1]) for x, v in stat.items() if x != primary}
    return out


def pretty(r):
    """Coefficients in percent, rounded for display. Verdicts are taken before this step."""
    if not isinstance(r, dict):
        return r
    if "coef" in r:
        q = {"coef_pct": None if not np.isfinite(r["coef"]) else round(100 * r["coef"], 3),
             "t": None if not np.isfinite(r["t"]) else round(r["t"], 2)}
        return {**q, **{a: pretty(b) for a, b in r.items() if a not in ("coef", "t")}}
    return {a: pretty(b) for a, b in r.items()}


def run(e, sid, s):
    y, xs, p = s["y"], s["xs"], s["primary"]
    main = fit(e, y, xs, p, all_coefs=True)
    v = k.verdict(s["sign"], *[(main[a]["coef"], main[a]["t"], main[a]["periods"]) for a in ("primary", "confirm")])
    return pretty({
        "id": sid, "name": s["name"], "sign": s["sign"], "label": y, "regressors": xs, "coefficient": p,
        "hurdle": k.HURDLE, "primary": main["primary"], "confirm": main["confirm"], "verdict": v,
        "horizons": {str(H): fit(e, c, xs, p) for H, c in s["horizons"].items()},
        "bot72": {"min_events_per_quarter": MIN_BOT72, **fit(e[e.bot72], y, xs, p, MIN_BOT72)},
        "ex_technology": fit(e[e.sector != "Technology"], y, xs, p),
        "descriptive": {a: fit(e, *b) for a, b in s["extra"].items()},
        "choices": s["choices"]})


def frame():
    P, ev = k.load()
    e = k.event_frame(P, ev)
    return P, ev, e, {sid: f(P, ev, e) for sid, f in SIGNALS.items()}


def main():
    _, _, e, specs = frame()
    out = [run(e, sid, s) for sid, s in specs.items()]
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=1) + "\n")
    cell = lambda r: f"{r['coef_pct']:+7.3f} ({r['t']:+5.2f})" if r["coef_pct"] is not None else f"{'n/a':>15}"
    print(f"universe events {len(e):,}; coefficient in %, Newey-West t in brackets; PASS needs |t| >= {k.HURDLE}")
    print(f"{'id':17}{'sign':5}{'PRIMARY 08-22':>17}{'q':>4}{'n':>7}{'CONFIRM 23-26':>17}{'q':>4}{'n':>7}  verdict")
    for r in out:
        a, b = r["primary"], r["confirm"]
        print(f"{r['id']:17}{r['sign'][:3]:5}{cell(a):>17}{a['periods']:4}{a['n']:7}{cell(b):>17}{b['periods']:4}{b['n']:7}  {r['verdict']}")
    for sample in ("primary", "confirm"):
        print(f"\n{sample.upper()} by horizon, then the two cuts at the verdict horizon")
        print(f"{'id':17}" + "".join(f"{h:>17}" for h in ("5", "10", "20", "60", "bot72", "ex-Tech")))
        for r in out:
            cs = [r["horizons"][str(H)][sample] for H in k.HORIZONS] + [r["bot72"][sample], r["ex_technology"][sample]]
            print(f"{r['id']:17}" + "".join(f"{cell(c):>17}" for c in cs))
    print("\nControls and descriptive legs (cannot change a verdict)")
    for r in out:
        for c in r["primary"]["controls"]:
            print(f"{r['id']:17}{c:24}{cell(r['primary']['controls'][c]):>17}{cell(r['confirm']['controls'][c]):>17}")
        for c, v in r["descriptive"].items():
            print(f"{r['id']:17}{c:24}{cell(v['primary']):>17}{cell(v['confirm']):>17}")


if __name__ == "__main__":
    main()
