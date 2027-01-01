"""Attention and lottery signals: E03, E08, N01, N02. Rules in ../PROTOCOL.md, specs in ../test_queue.json.

Run: SIGNAL_OUT_DIR=... SIGNAL_DATA_DIR=... python test_attention.py
Prints a table and writes ../results/attention.json.

Notation: t is the announcement session, entry is the open of t+2. Every score uses data up to the
close of t+1 at the latest (the $5 floor also reads the entry open).
"""
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import core as k

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
RESULTS = HERE.parent / "results" / "attention.json"
SPECS = {s["id"][:3]: s for s in json.loads((HERE.parent / "test_queue.json").read_text())}
BOT72_MIN_N = 15            # descriptive only: 72 names never reach the protocol's 100 events a quarter
PLACEBO_DRAWS = 10

# Entries marked CORRECTED replaced a bug or a less literal reading after an independent rebuild disagreed on E03. Each was
# ruled on from the wording of the protocol and the spec; FIRST_RUN keeps the original numbers. The rest predate any run.
COMMON = [
    "CORRECTED: the $5 floor uses the open of t+2 as it traded, with later splits undone (PROTOCOL.md: 'price at least "
    "$5 at entry'). the first version of core.event_frame used the close of t+1 adjusted for FUTURE splits, which is look-ahead.",
    "CORRECTED: the announcement date is the session it rolls to (E01), for the quarter, the sample split and the 91 days.",
    "'Liquid stocks' means the protocol's top-1,000 universe on the as-of session.",
    "12-1 momentum is the total return from the close of t-252 to the close of t-21, ranked in the universe on t.",
    "20-day realized volatility is the standard deviation of daily total returns over the 20 sessions ending t-6, "
    "ranked in the universe on t-6, so it has the same as-of date as MAX5.",
    "None of the four specs needs shares outstanding or a monthly cross-section, so neither is used.",
]
PRICE_EAR = ("CORRECTED: the announcement return uses price closes, as E02 defines it; core.add_ear includes dividends.")
FULL_SUE = ("CORRECTED: SUE uses every quarter with EPS on file (E01: 'previous 8 seasonal changes'). the first version of core.event_frame saw "
            "only quarters whose announcement date is known, so many events had no SUE and were dropped.")
CHOICES = {
    "E03": COMMON + [
        "MAX5 uses total returns over the 21 sessions t-26 to t-6, at least 15 valid, with no outlier filter.",
        "Primary regression: y5 on MAX5 rank, volatility rank and momentum rank.",
        "Early-entry version moves only the start of the label (open of t+1) and keeps the exit at the close of t+6.",
    ],
    "E08": COMMON[:3] + COMMON[5:] + [
        PRICE_EAR,
        "Mean volume needs both t and t+1, and at least 40 of the 55 sessions t-60 to t-6.",
        "'Past events only' is an expanding window: every universe event from an earlier calendar quarter, back to 2005.",
        "The score is percentile-ranked against announcements in the prior 91 calendar days, as in E01. PROTOCOL.md ranks "
        "every score that is not a flag, so the coefficient is top-to-bottom, not per standard deviation.",
        "Main effect is univariate: y20 on the ranked score, no controls, because the spec names none.",
    ],
    "N01": COMMON[:4] + COMMON[5:] + [
        PRICE_EAR, FULL_SUE,
        "CORRECTED: an announcement without a beta still counts in the prior-91-day windows.",
        "Both t and t+1 are compared with the same 60-day mean volume (t-60 to t-1), so the announcement session "
        "cannot inflate the base for t+1. s is t+1 only when its volume is strictly higher.",
        "CORRECTED: GAP is open/close - 1 on prices, as the formula says; the first run used the total-return index.",
        "The 60-day stdev of daily returns covers t-60 to t-1.",
        "The V1 median is over all universe events in the prior 91 calendar days, including those with G = 0.",
        "Sector return compounds core.sector_ex_self over t-251 to t-21, at least 200 valid days; events without a "
        "sector return are dropped.",
        "The spec defines the score, so it is not re-ranked. G = 0 gives a score of 0 and the event stays in the "
        "sample. The coefficient is per score point; the full range (-1.5 to +1.5) is three points.",
    ],
    "N02": COMMON[:3] + COMMON[4:] + [
        PRICE_EAR, FULL_SUE,
        "Sector control is a full set of sector dummies, applied by demeaning the regressors within quarter and "
        "sector (identical coefficients). Missing sector is its own group. Beta is raw, volatility is ranked.",
        "Placebo: each kept event moves to a random session t+28 to t+50 such that neither the MAX5 window nor the "
        "label window contains an announcement; MAX5, volatility and label are recomputed there, beta is kept. "
        f"Coefficients are averaged over {PLACEBO_DRAWS} draws.",
        "The spec says the earnings difference must exceed the placebo difference, so a PASS or WEAK is cut to FAIL "
        "if the PRIMARY placebo coefficient is at least as large.",
    ],
}

FIRST_RUN = {               # (coefficient %, t, periods, n) on core.event_frame, before the corrections above
    "E03": ((-0.393, -1.95, 60, 48236), (-0.044, -0.15, 16, 15115), "FAIL"),
    "E08": ((0.255, 1.21, 60, 48247), (0.572, 1.45, 16, 15112), "FAIL"),
    "N01": ((0.039, 0.66, 60, 46507), (-0.008, -0.21, 16, 13995), "FAIL"),
    "N02": ((0.056, 0.60, 60, 15017), (-0.014, -0.13, 16, 4358), "FAIL"),
}


# ---- features ----

def window(M, t, n, lo, hi):
    """Events x sessions matrix of M over t+lo .. t+hi."""
    return M[t[:, None] + np.arange(lo, hi + 1), n[:, None]]


def mean_obs(x, min_obs, axis=0):
    ok = np.isfinite(x)
    c = ok.sum(axis)
    return np.where(c >= min_obs, np.where(ok, x, 0.0).sum(axis) / np.maximum(c, 1), np.nan)


def std_obs(x, min_obs, axis=0):
    dev = (x - np.expand_dims(mean_obs(x, min_obs, axis), axis)) ** 2
    c = np.isfinite(x).sum(axis)
    return np.sqrt(mean_obs(dev, min_obs, axis) * c / np.maximum(c - 1, 1))


def vs_universe(P, feature, asof, n, reduce):
    """feature(a) returns one value per stock at session a; reduce(sorted universe values, event values)."""
    out, order = np.full(len(asof), np.nan), np.argsort(asof, kind="stable")
    for i in np.split(order, np.flatnonzero(np.diff(asof[order])) + 1):
        a = asof[i[0]]
        x = feature(a)
        x = np.where(np.isfinite(x), x, np.nan)
        u = np.sort(x[P["member"][a] & np.isfinite(x)])
        if len(u):
            out[i] = reduce(u, x[n[i]])
    return out


def pct_rank(u, v):
    r = (np.searchsorted(u, v, "left") + np.searchsorted(u, v, "right")) / 2 / len(u) - 0.5
    return np.where(np.isfinite(v), r, np.nan)


def max5_rank(P, t, n):
    def max5(a):
        x = P["R"][a - 20:a + 1]
        top = np.sort(np.where(np.isfinite(x), x, -np.inf), axis=0)[-5:].mean(0)
        return np.where(np.isfinite(x).sum(0) >= 15, top, np.nan)
    return vs_universe(P, max5, t - 6, n, pct_rank)


def vol_rank(P, t, n):
    return vs_universe(P, lambda a: std_obs(P["R"][a - 19:a + 1], 15), t - 6, n, pct_rank)


def momentum_rank(P, t, n):
    return vs_universe(P, lambda a: P["TRC"][a - 21] / P["TRC"][a - 252] - 1, t, n, pct_rank)


def abnormal_volume(P, t, n):
    """log(mean volume t..t+1) - log(mean volume t-60..t-6), minus the universe median of the same quantity."""
    def raw(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(mean_obs(P["V"][a:a + 2], 2)) - np.log(mean_obs(P["V"][a - 60:a - 5], 40))
    return vs_universe(P, raw, t, n, lambda u, v: v - np.median(u))


# ---- estimation ----

def absorb(df, y, xs, group):
    """Demean the regressors within quarter and group, which equals adding a full set of group dummies."""
    df = df.dropna(subset=[y, *xs]).copy()
    df[xs] = df[xs] - df.groupby(["q", group])[xs].transform("mean")
    return df


def run(df, y, xs, primary, sign, min_n=100, within=None):
    return k.report(absorb(df, y, xs, within) if within else df, y, xs, primary, sign, min_n=min_n)


def evaluate(sid, df, xs, primary, secondary, within=None):
    """The primary regression, then the same regression on other horizons and subsets."""
    s = SPECS[sid]
    sign, H = s["expected_sign"], s["holding_days"]
    main = run(df, f"y{H}", xs, primary, sign, within=within)

    def cut(sub, h=H, min_n=100):
        r = run(sub, f"y{h}", xs, primary, sign, min_n, within)
        return {"primary": r["primary"], "confirm": r["confirm"]}
    return {
        "id": sid, "queue_id": s["id"], "name": s["name"], "sign": sign, "horizon": H,
        "primary": main["primary"], "confirm": main["confirm"], "verdict": main["verdict"],
        "horizons": {str(h): cut(df, h) for h in k.HORIZONS},
        "bot72": cut(df[df.bot72], min_n=BOT72_MIN_N),
        "ex_technology": cut(df[df.sector != "Technology"]),
        "secondary": secondary, "interpretation_choices": CHOICES[sid],
    }


# ---- signals ----

def e03_lottery_unwind(P, ev, e):
    """Stocks with lottery-like returns before the print underperform in the five days after it."""
    xs = ["max5_r", "vol_r", "mom_r"]
    t, n, beta = e.t.to_numpy(), e.n.to_numpy(), e.beta.to_numpy()
    e = e.assign(early=k.fwd(P, t, n, 6, entry=1, beta=beta))
    return evaluate("E03", e, xs, "max5_r", {
        "entry at open of t+1, same exit": run(e, "early", xs, "max5_r", "negative"),
        "MAX5 rank without controls": run(e, "y5", ["max5_r"], "max5_r", "negative"),
        "correlation of MAX5 rank and volatility rank": round(e.max5_r.corr(e.vol_r), 3),
    })


def e08_unexplained_volume(P, ev, e):
    """Announcement volume beyond what the price move explains predicts higher returns, whatever the news."""
    e = e.assign(avol=abnormal_volume(P, e.t.to_numpy(), e.n.to_numpy()), resid=np.nan, uvol=np.nan)
    fit = e.dropna(subset=["avol", "ear"])
    X = lambda d: np.column_stack([np.ones(len(d)), d.ear.clip(lower=0), -d.ear.clip(upper=0)])
    for q, g in fit.groupby("q"):
        past = fit[fit.q < q]
        if len(past) < 500:
            continue
        b, rss = np.linalg.lstsq(X(past), past.avol, rcond=None)[:2]
        e.loc[g.index, "resid"] = g.avol - X(g) @ b
        e.loc[g.index, "uvol"] = e.resid[g.index] / np.sqrt(rss[0] / (len(past) - 3))
    e["uvol_r"] = k.prior_rank(e, "uvol")
    e["news"] = np.sign(e.sue)
    e["uvol_x_news"] = e.uvol_r * e.news
    return evaluate("E08", e, ["uvol_r"], "uvol_r", {
        "interaction with sign(SUE)": run(e, "y20", ["uvol_x_news", "uvol_r", "news"], "uvol_x_news", "positive"),
        "share of abnormal volume variance explained by the move": round(
            1 - e.resid.var() / e.avol[e.resid.notna()].var(), 3),
    })


def n01_gap_held(P, ev, e):
    """A gap continues only when the session extends it, volume is heavy and sector-relative momentum agrees."""
    e = e[e.t + 1 < len(P["dates"])].copy()
    t, n, spy = e.t.to_numpy(), e.n.to_numpy(), P["spy"]
    base = mean_obs(window(P["V"], t, n, -60, -1), 40, axis=1)
    base[base == 0] = np.nan
    v0, v1 = P["V"][t, n] / base, P["V"][t + 1, n] / base
    s = t + (v1 > v0)
    gap = P["O"][s, n] / P["C"][s - 1, n] - P["O"][s, spy] / P["C"][s - 1, spy]
    day = P["C"][s, n] / P["O"][s, n] - P["C"][s, spy] / P["O"][s, spy]
    sd = std_obs(window(P["R"], t, n, -60, -1), 40, axis=1)
    e["G"] = np.where(np.abs(gap) < 0.5 * sd, 0.0, np.sign(gap))
    e["relvol"] = np.where(np.isfinite(v0) & np.isfinite(v1), np.maximum(v0, v1), np.nan)

    sector = window(np.log1p(k.sector_ex_self(P, ev)), t, n, -251, -21)
    sector = np.where(np.isfinite(sector).sum(1) >= 200, np.exp(np.nansum(sector, axis=1)) - 1, np.nan)
    relative = P["TRC"][t - 21, n] / P["TRC"][t - 252, n] - 1 - sector

    flags = ((np.sign(day) == e.G).astype(float) + (k.prior_rank(e, "relvol") > 0) + (np.sign(relative) == e.G))
    known = np.isfinite(gap) & np.isfinite(day) & np.isfinite(sd) & np.isfinite(relative) & e.relvol.notna()
    e["agree"] = flags.where(known)
    e["score"] = e.G * (e.agree - 1.5)

    signed = e[(e.G != 0) & e.agree.notna()].assign(cont=lambda d: d.G * d.y10)
    by_flags = {}
    for name, span in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        for c, g in k.between(signed, span).dropna(subset=["cont"]).groupby("agree"):
            m, tv, _ = k.nw_t(g.groupby("q").cont.mean())
            by_flags[f"{name}, {int(c)} flags"] = {"mean_pct": round(100 * m, 3), "t": round(tv, 2), "n": len(g)}
    return evaluate("N01", e, ["score", "G", "ear_r", "sue_r", "mom_r"], "score", {
        "10-day return in the gap direction by number of agreeing flags": by_flags,
        "share of events with G = 0": round((e.G[e.agree.notna()] == 0).mean(), 3),
    })


def n02_good_news_not_lottery(P, ev, e, placebo=True):
    """Among good prints, low-MAX stocks beat high-MAX stocks over the next five days."""
    xs = ["low_max", "beta", "vol_r"]
    good = e[(e.sue > 0) & (e.ear > 0)].copy()
    good["low_max"] = (good.max5_r < 0).astype(float).where(good.max5_r.notna())
    r = evaluate("N02", good, xs, "low_max", {}, within="sector")
    if not placebo:
        return r

    draws = [placebo_events(P, ev, good, np.random.default_rng(i)) for i in range(PLACEBO_DRAWS)]
    slope = lambda d: k.fama_macbeth(absorb(d, "y5", xs, "sector"), "y5", xs, "q").low_max
    fake = pd.concat([slope(d) for d in draws], axis=1).mean(axis=1)
    real = slope(good)
    for name, span in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        inside = lambda b: b[(b.index >= pd.Period(span[0], "Q")) & (b.index <= pd.Period(span[1], "Q"))]
        for label, b in (("placebo", fake), ("earnings minus placebo", (real - fake).dropna())):
            m, tv, T = k.nw_t(inside(b))
            r["secondary"][f"{label}, {name}"] = {"coef_pct": round(100 * m, 3), "t": round(tv, 2), "periods": T}
    r["placebo_beaten"] = bool(r["primary"]["coef_pct"] > r["secondary"]["placebo, primary"]["coef_pct"])
    if not r["placebo_beaten"]:
        r["verdict"] = "FAIL"
    return r


def placebo_events(P, ev, good, rng):
    """Move each event to a random session whose MAX5 and label windows contain no announcement."""
    prints = {n: np.sort(g.to_numpy()) for n, g in ev.groupby("n").t}
    moved = np.full(len(good), -1)
    for i, (t, n) in enumerate(zip(good.t, good.n)):
        c = np.arange(t + 28, min(t + 51, len(P["dates"])))
        a = prints[n]
        c = c[np.searchsorted(a, c - 27, "left") == np.searchsorted(a, c + 6, "right")]
        if len(c):
            moved[i] = rng.choice(c)
    g = good[moved >= 0].copy()
    t, n = moved[moved >= 0], g.n.to_numpy()
    rank = max5_rank(P, t, n)
    g["low_max"] = np.where(np.isfinite(rank), rank < 0, np.nan)
    g["vol_r"], g["y5"] = vol_rank(P, t, n), k.fwd(P, t, n, 5, beta=g.beta.to_numpy())
    return g


# ---- run ----

def frame(P, ev):
    """core.event_frame with the CORRECTED readings above, plus the features the four signals share."""
    e = ev[ev.member & (ev.d >= "2005-01-01") & (ev.t + 2 < len(P["dates"]))].copy()
    e["d"] = pd.to_datetime(P["dates"][e.t])
    e = e[(k.traded_open(P)[e.t + 2, e.n] >= 5) & (e.d <= k.CONFIRM[1])]
    e = k.add_full_sue(e).sort_values(["t", "symbol"]).reset_index(drop=True)
    e["sector"] = e.sector.fillna("Unknown")
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["beta"] = k.event_beta(P, t, n)
    e = k.add_ear({**P, "TRC": P["C"].astype(float)}, e)
    for H in k.HORIZONS:
        e[f"y{H}"] = k.fwd(P, t, n, H, beta=e.beta.to_numpy())
    e["sue_r"], e["ear_r"], e["q"] = k.prior_rank(e, "sue"), k.prior_rank(e, "ear"), e.d.dt.to_period("Q")
    e["max5_r"], e["vol_r"], e["mom_r"] = max5_rank(P, t, n), vol_rank(P, t, n), momentum_rank(P, t, n)
    return e


SIGNALS = (e03_lottery_unwind, e08_unexplained_volume, n01_gap_held, n02_good_news_not_lottery)


def no_nan(x):
    """NaN is not valid JSON; write null."""
    if isinstance(x, dict):
        return {key: no_nan(v) for key, v in x.items()}
    if isinstance(x, list):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and np.isnan(x) else x


def line(label, r):
    return f"  {label:34s}" + "".join(
        f"{r[p]['coef_pct']:+9.3f}% t={r[p]['t']:+5.2f} T={r[p]['periods']:2d} n={r[p]['n']:6,d}  |"
        for p in ("primary", "confirm"))


def main():
    P, ev = k.load()
    e = frame(P, ev)
    results = [f(P, ev, e) for f in SIGNALS]
    # 151 of the 2026Q3 EPS values are exactly 0.00 (CAT, BMY, PGR...), which looks like missing data. Sensitivity only.
    repaired = k.add_full_sue(e, blank_zero=True)
    repaired["sue_r"] = k.prior_rank(repaired, "sue")
    for r, f in zip(results, SIGNALS):
        *spans, v = FIRST_RUN[r["id"]]
        r["first_run"] = {name: dict(zip(("coef_pct", "t", "periods", "n"), x))
                          for name, x in zip(("primary", "confirm"), spans)} | {"verdict": v}
        for x in r["secondary"].values():
            if isinstance(x, dict):
                x.pop("verdict", None)          # descriptive cuts do not get a verdict
        if r["id"] in ("N01", "N02"):
            q = f(P, ev, repaired) if r["id"] == "N01" else f(P, ev, repaired, placebo=False)
            r["zero_eps_blanked"] = {x: q[x] for x in ("primary", "confirm")}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(no_nan(results), indent=1, allow_nan=False) + "\n")
    for r in results:
        print(f"\n{r['id']} {r['name']}  [{r['sign']}, H={r['horizon']}]  verdict {r['verdict']}")
        print(line("PRIMARY 2008-22 | CONFIRM 2023-26", r))
        for h, x in r["horizons"].items():
            print(line(f"H={h}", x))
        for key in ("bot72", "ex_technology", "zero_eps_blanked", "first_run"):
            if key in r:
                print(line(key, r[key]), r[key].get("verdict", ""))
        for key, x in r["secondary"].items():
            print(line(key, x) if isinstance(x, dict) and "primary" in x else f"  {key}: {json.dumps(no_nan(x))}")


if __name__ == "__main__":
    main()
