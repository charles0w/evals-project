"""O01: is the option the bot buys after a print overpriced? Pilot on the bot's own snapshots.

Spec: ../test_queue.json (O01_POST_PRINT_IV_RICHNESS). Underpowered by design: one or two
earnings seasons. It is registered as a pilot, and no verdict here can exceed WEAK.

Run: SIGNAL_OUT_DIR=<panel dir> python test_options.py <path to ai-trading-bot>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import core as k

RATE = 0.037


def bs_call(S, K, T, v, r=RATE):
    if T <= 0 or v <= 0:
        return max(S - K, 0.0), float(S > K)
    N = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))  # noqa: E731
    d1 = (math.log(S / K) + (r + v * v / 2) * T) / (v * math.sqrt(T))
    return S * N(d1) - K * math.exp(-r * T) * N(d1 - v * math.sqrt(T)), N(d1)


def boot(x, g, f=np.mean, B=4000):
    rng, df = np.random.default_rng(1), pd.DataFrame({"x": x, "g": g})
    parts = [p.x.to_numpy() for _, p in df.groupby("g")]
    b = [f(np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])) for _ in range(B)]
    return [round(100 * float(v), 2) for v in (f(df.x.to_numpy()), *np.percentile(b, [2.5, 97.5]))]


def ordinary_days(P, ev, snap, lr):
    """The same comparison away from earnings: IV against 5-session volatility in print-free windows."""
    rng, out = np.random.default_rng(3), []
    ix = {s: i for i, s in enumerate(P["symbols"])}
    prints = {s: np.sort(g.t.to_numpy()) for s, g in ev.groupby("symbol")}
    for r in snap.itertuples():
        p = prints.get(r.symbol)
        if p is None or r.symbol not in ix:
            continue
        since = r.t - p[p <= r.t].max() if (p <= r.t).any() else 99
        if since <= 5:
            continue
        c = rng.integers(max(r.t - 760, 1), r.t - 6, 60)
        c = c[np.searchsorted(p, c - 1) == np.searchsorted(p, c + 6, "right")][:12]
        hv = [np.nanstd(lr[a:a + 5, ix[r.symbol]], ddof=1) * 252 ** .5 for a in c]
        if len(hv) >= 8 and np.median(hv) > 0:
            out.append(r.atm_iv / np.median(hv))
    return {"snapshots": len(out), "median_ratio": round(float(np.median(out)), 2), "share_above": round(float(np.mean(np.array(out) > 1)), 2)}


def main(repo):
    P, ev = k.load()
    dates, ix = P["dates"], {s: i for i, s in enumerate(P["symbols"])}
    snap = pd.DataFrame(json.loads(x) for x in open(Path(repo) / "data/chain_snapshots.jsonl"))
    snap["t"] = np.searchsorted(dates, snap.date.to_numpy("datetime64[D]"))
    snap = snap[(snap.t < len(dates)) & snap.atm_iv.between(0.03, 5)].drop_duplicates(["symbol", "t"])
    key = {(r.symbol, r.t): r for r in snap.itertuples()}
    lr = np.log(P["C"][1:] / P["C"][:-1])
    rows = []
    for e in ev[ev.bot72 & (ev.d >= "2026-07-15")].itertuples():
        past = ev[(ev.symbol == e.symbol) & (ev.t < e.t)].t.to_numpy()[-12:]
        hv = [np.nanstd(lr[t + 1:t + 6, e.n], ddof=1) * 252 ** .5 for t in past]      # sessions d+2..d+6
        entry = next((key[(e.symbol, t)] for t in range(e.t + 1, e.t + 6) if (e.symbol, t) in key), None)
        if entry is None or len(hv) < 8:
            continue
        x = key.get((e.symbol, entry.t + 5))
        T = (np.datetime64(entry.expiry) - dates[entry.t]).astype(int) / 365
        mid, delta = bs_call(entry.spot, entry.strike, T, entry.atm_iv)
        row = {"symbol": e.symbol, "week": str(pd.Timestamp(dates[entry.t]).to_period("W")), "iv": entry.atm_iv,
               "rich": math.log(entry.atm_iv / np.median(hv)),
               # Medians of 5-day volatilities run low, so also compare with their root mean square.
               "rich_rms": math.log(entry.atm_iv / np.sqrt(np.mean(np.square(hv)))), "spread": (entry.spread_pct or np.nan) / 100,
               "break_even": np.nan}
        rows.append(row)
        if x is None:
            continue
        S1 = float(P["C"][x.t, e.n])
        T1 = (np.datetime64(entry.expiry) - dates[x.t]).astype(int) / 365
        out, _ = bs_call(S1, entry.strike, T1, x.atm_iv)
        row.update(opt=out / mid - 1, stock=S1 / entry.spot - 1, d_iv=x.atm_iv - entry.atm_iv,
                   hedged=(out - mid - delta * (S1 - entry.spot)) / mid,
                   break_even=(entry.spread_pct / 100 * mid - (bs_call(entry.spot, entry.strike, T1, x.atm_iv)[0] - mid)) / delta / entry.spot)
    d = pd.DataFrame(rows)
    f = d.dropna(subset=["hedged"]).copy()
    g = f.week
    r = float(f[["rich", "hedged"]].corr(method="spearman").iloc[0, 1])
    rng, wk = np.random.default_rng(2), list(f.groupby("week").groups.values())
    bs = [f.loc[np.concatenate([wk[j] for j in rng.integers(0, len(wk), len(wk))]), ["rich", "hedged"]].corr(method="spearman").iloc[0, 1] for _ in range(2000)]
    res = {"id": "O01", "sign": "negative", "events_with_entry": len(d), "events_with_exit": len(f), "weeks": int(g.nunique()),
           "median_iv_over_usual_post_print_vol": round(float(np.exp(d.rich.median())), 2),
           "share_priced_above_own_history": round(float((d.rich > 0).mean()), 2),
           "stricter_yardstick_rms": {"median_ratio": round(float(np.exp(d.rich_rms.median())), 2), "share_above": round(float((d.rich_rms > 0).mean()), 2)},
           "ordinary_days_same_yardstick": ordinary_days(P, ev, snap, lr),
           "median_spread_pct_of_trades_followed": round(100 * float(f.spread.median()), 1),
           "share_profitable_after_full_spread": round(float((f.opt > f.spread.fillna(f.spread.median())).mean()), 2),
           "spearman_richness_vs_hedged_return": round(r, 2), "spearman_95ci": [round(float(v), 2) for v in np.nanpercentile(bs, [2.5, 97.5])],
           "median_quoted_spread_pct": round(100 * float(d.spread.median()), 1),
           "stock_5d_pct_and_ci": boot(f.stock, g), "call_5d_at_mid_pct_and_ci": boot(f.opt, g),
           "call_5d_half_spread_pct_and_ci": boot(f.opt - f.spread.fillna(f.spread.median()) / 2, g),
           "call_5d_full_spread_pct_and_ci": boot(f.opt - f.spread.fillna(f.spread.median()), g),
           "delta_hedged_5d_pct_and_ci": boot(f.hedged, g), "mean_iv_change_points": round(100 * float(f.d_iv.mean()), 2),
           "median_stock_move_needed_to_break_even_pct": round(100 * float(f.break_even.median()), 2)}
    res["verdict"] = "WEAK" if r < 0 and res["spearman_95ci"][1] < 0 else "FAIL"
    print(json.dumps(res, indent=1))
    Path(__file__).resolve().parent.parent.joinpath("results/options.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
