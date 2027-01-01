"""Independent audit of ai-trading-bot's real prediction ledger.

Asks what the bot's weekly scorecard does not:
  1. Do the recorded prices agree with an independent source?
  2. Does any component beat "always up" and SPY on the same names and dates?
  3. How many independent bets are there once repeat calls are collapsed?
  4. Is the LLM's direction just an echo of the move that already happened?
  5. What did the outage (no calls after 2026-09-15) cost, and what would the model have said?

Run: SIGNAL_OUT_DIR=<panel dir> python ledger_audit.py <path to ai-trading-bot> [out.json]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "signals"))
import core as k  # noqa: E402

RNG = np.random.default_rng(7)


def wilson(h, n, z=1.96):
    p, d = h / n, 1 + z * z / n
    c, w = (p + z * z / (2 * n)) / d, z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(c - w, 3), round(c + w, 3)]


def cluster_ci(x, g, B=5000):
    """Mean of x with a 95% bootstrap interval that resamples whole clusters."""
    df = pd.DataFrame({"x": x, "g": g}).dropna()
    s = df.groupby("g").x.agg(["sum", "size"]).to_numpy(float)
    i = RNG.integers(0, len(s), (B, len(s)))
    b = s[i, 0].sum(1) / s[i, 1].sum(1)
    return [round(float(v), 3) for v in (df.x.mean(), *np.percentile(b, [2.5, 97.5]))]


def bot_features(P, t, n, ed_t):
    """The live bot's model inputs, rebuilt from closes (atb/features.py)."""
    C = P["C"][:, n]
    if t < 274 or not np.isfinite(C[t]) or not np.isfinite(C[ed_t]):
        return None
    r = np.diff(np.log(C[t - 20:t + 1]))
    return {"sue": 0.0, "post_earnings_return": float(C[t] / C[ed_t] - 1),
            "mom_12_1": float(C[t - 21] / C[t - 273] - 1), "mom_6_1": float(C[t - 21] / C[t - 147] - 1),
            "realized_vol_20d": float(np.nanstd(r, ddof=1) * math.sqrt(252))}


def model_call(m, x):
    p = 1 / (1 + math.exp(-(m["bias"] + sum(m["weights"][f] * x[f] for f in m["features"]))))
    return ("flat", 0.5) if abs(p - 0.5) < 0.02 else (("up", p) if p > 0.5 else ("down", 1 - p))


def main(repo, out=None):
    P, ev = k.load()
    dates = P["dates"]
    ix = {s: i for i, s in enumerate(P["symbols"])}
    tix = lambda d: int(np.searchsorted(dates, np.datetime64(d)))  # noqa: E731
    rows = [json.loads(x) for x in open(Path(repo) / "data/predictions.jsonl") if x.strip()]
    df = pd.DataFrame([{**{c: r[c] for c in ("id", "date", "symbol", "direction", "entry_ref", "exit_ref",
                        "graded_date", "correct", "return_pct", "conviction")},
                        "comp": (r.get("meta") or {}).get("component", "legacy")} for r in rows])
    df["s"] = np.where(df.direction == "up", 1, -1)
    df["move"] = (df.exit_ref / df.entry_ref - 1) * 100
    df["spy"] = [100 * (P["C"][tix(b), P["spy"]] / P["C"][tix(a), P["spy"]] - 1) for a, b in zip(df.date, df.graded_date)]
    df["excess"] = df.s * (df.move - df.spy)
    df["week"] = pd.to_datetime(df.date).dt.to_period("W").astype(str)
    res = {"rows": len(df)}

    # 1. price check against independent closes on the grading day
    chk = [(r.exit_ref / P["C"][tix(r.graded_date), ix[r.symbol]] - 1) * 100 for r in df.itertuples()
           if r.symbol in ix and np.isfinite(P["C"][tix(r.graded_date), ix[r.symbol]])]
    res["price_check"] = {"rows_checked": len(chk), "median_abs_diff_pct": round(float(np.median(np.abs(chk))), 2),
                          "rows_off_by_more_than_3pct": int(np.sum(np.abs(chk) > 3))}
    hold = [tix(b) - tix(a) for a, b in zip(df.date, df.graded_date)]
    res["holding_sessions"] = {str(a): int(b) for a, b in pd.Series(hold).value_counts().sort_index().items()}

    # 2-3. each component against its baselines
    res["components"] = {}
    for c, g in df.groupby("comp"):
        n, h, up = len(g), int(g.correct.sum()), int((g.move > 0).sum())
        res["components"][c] = {
            "calls": n, "stocks": int(g.symbol.nunique()), "weeks": int(g.week.nunique()),
            "share_up_calls": round(float((g.s > 0).mean()), 2),
            "hit_rate": round(h / n, 3), "hit_rate_95ci_naive": wilson(h, n),
            "always_up_hit_rate_same_rows": round(up / n, 3),
            "mean_directional_return_pct": round(float(g.return_pct.mean()), 2),
            "excess_vs_spy_pct_and_95ci_clustered_by_week": cluster_ci(g.excess, g.week) if g.week.nunique() > 2 else None,
            "beat_spy_rate": round(float((g.excess > 0).mean()), 3)}

    # 4. does the LLM echo the post-earnings move?
    evs = {s: g.sort_values("t") for s, g in ev.groupby("symbol")}

    def last_event(sym, t):
        g = evs.get(sym)
        g = g[g.t < t] if g is not None else None
        return None if g is None or g.empty else g.iloc[-1]
    echo = []
    for r in df[df.comp == "llm"].itertuples():
        t, e = tix(r.date), last_event(r.symbol, tix(r.date))
        if e is not None and r.symbol in ix:
            mv = P["C"][t, ix[r.symbol]] / P["C"][e.t - 1, ix[r.symbol]] - 1
            echo.append((r.s, np.sign(mv), bool(r.correct)))
    res["llm_echo"] = {"n": len(echo), "same_sign_as_move_since_print": round(float(np.mean([a == b for a, b, _ in echo])), 3)}

    # 5. rebuild the model's calls; check them on the live period, then fill the outage
    m = json.load(open(Path(repo) / "data/model.json"))
    live = {(r.symbol, r.date): r for r in df[df.comp == "ml"].itertuples()}
    bot = ev[ev.bot72 & (ev.d >= "2026-07-20") & (ev.d <= "2026-12-22")]
    last, sim = len(dates) - 1, []
    for e in bot.itertuples():
        for t in range(e.t, min(e.t + 6, last + 1)):
            age = int((dates[t] - np.datetime64(e.d.date())) / np.timedelta64(1, "D"))
            if not 1 <= age <= 5:
                continue
            x = bot_features(P, t, e.n, e.t)
            if x is None:
                continue
            d, p = model_call(m, x)
            z = next((j for j in range(t + 1, last + 1) if (dates[j] - dates[t]) / np.timedelta64(1, "D") >= 5), None)
            if d == "flat" or z is None:
                continue
            s = 1 if d == "up" else -1
            mv = 100 * (P["C"][z, e.n] / P["C"][t, e.n] - 1)
            sp = 100 * (P["C"][z, P["spy"]] / P["C"][t, P["spy"]] - 1)
            sim.append({"symbol": e.symbol, "date": str(dates[t]), "age": age, "event": f"{e.symbol}-{e.d.date()}", "s": s,
                        "p": p, "ret": s * mv, "excess": s * (mv - sp), "up": mv > 0})
    sim = pd.DataFrame(sim)
    both = [(r.s, live[(r.symbol, r.date)].s, r.p, live[(r.symbol, r.date)].conviction)
            for r in sim.itertuples() if (r.symbol, r.date) in live]
    a = np.array(both, float)
    res["rebuild_check"] = {"matched_live_rows": len(both), "live_ml_rows": len(live),
                            "same_direction": round(float((a[:, 0] == a[:, 1]).mean()), 3),
                            "median_abs_probability_gap": round(float(np.median(np.abs(a[:, 2] - a[:, 3]))), 3)}
    gap = sim[sim.date > "2026-09-15"].copy()
    gap["week"] = pd.to_datetime(gap.date).dt.to_period("W").astype(str)
    res["outage"] = {"calls_the_model_would_have_logged": len(gap), "events": int(gap.event.nunique()),
                     "share_up_calls": round(float((gap.s > 0).mean()), 2),
                     "hit_rate": round(float((gap.ret > 0).mean()), 3),
                     "always_up_hit_rate_same_rows": round(float(gap.up.mean()), 3),
                     "mean_directional_return_pct": round(float(gap.ret.mean()), 2),
                     "excess_vs_spy_pct_and_95ci_clustered_by_week": cluster_ci(gap.excess, gap.week)}
    # Live calls plus the outage reconstruction, one row per call, clustered two ways.
    live_ml = df[df.comp == "ml"]
    allx = np.r_[live_ml.excess, gap.excess]
    wk = np.r_[live_ml.week, gap.week]
    res["live_plus_outage"] = {"calls": len(allx), "weeks": int(len(set(wk))),
        "excess_vs_spy_pct_and_95ci_clustered_by_week": cluster_ci(allx, wk),
        "note": "One earnings season each side. Bootstraps with this few weeks understate uncertainty."}
    res["outage"]["weeks"] = int(gap.week.nunique())
    txt = json.dumps(res, indent=2)
    print(txt)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(txt + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
