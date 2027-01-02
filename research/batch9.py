"""Batch 9: does a short dip in an uptrend bounce in single stocks, as it did in SPY? Rules: PROTOCOL-batch9.md.

Run: SIGNAL_DATA_DIR=<raw tables> python batch9.py <out.json> <panel folder> <features folder> [<same two for the smaller stocks>]
About a minute and 3 GB per panel.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "signals"))
import book as B  # noqa: E402
import core as k  # noqa: E402

PRIMARY, CONFIRM = ("2006-01", "2022-12"), ("2023-01", "2026-11")


def dips(C, low=10):
    """In or out of the dip at every close, for every stock: the rule of batch8.rsi2, started again after a gap in the prices."""
    T, N = C.shape
    up, dn, run, on = np.full(N, np.nan), np.full(N, np.nan), np.zeros(N, int), np.zeros((T, N), bool)
    c = np.nan_to_num(C)
    total = np.cumsum(c, axis=0)
    for t in range(1, T):
        good = np.isfinite(C[t]) & np.isfinite(C[t - 1])
        d = np.where(good, C[t] - C[t - 1], np.nan)
        run = np.where(good, run + 1, 0)                                    # changes in a row; closes in a row = run + 1
        u, v = np.maximum(d, 0), np.maximum(-d, 0)
        up, dn = np.where(np.isnan(up) | ~good, u, (up + u) / 2), np.where(np.isnan(dn) | ~good, v, (dn + v) / 2)
        if t < 200:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            rsi = np.where(dn > 0, 100 - 100 / (1 + up / dn), 100.0)
            long_, short_ = (total[t] - total[t - 200]) / 200, (total[t] - total[t - 5]) / 5
            enter = (run >= 199) & (rsi < low) & (C[t] > long_)
            on[t] = np.where(on[t - 1], (run >= 4) & ~(C[t] > short_), enter)
    return on


def positions(P, on, allowed, lag=1):
    """Held[t]: the stock is in the book from the open of t to the open of t+1. Bought only right after the dip began."""
    T, N = on.shape
    held, trades = np.zeros((T, N), bool), []
    start = on & ~np.vstack([np.zeros((1, N), bool), on[:-1]]) & allowed
    for e, n in zip(*np.where(start)):
        z = e
        while z < T and on[z, n]:                                           # off at the close of z
            z += 1
        a, b = e + lag, min(z + lag, T - 1)                                 # bought at the open of a, sold at the open of b
        t = a
        while t < b and P["ok"][t, n]:
            held[t, n] = True
            t += 1
        if t > a and z < T:
            trades.append((n, e, a, t))
    return held, pd.DataFrame(trades, columns=["n", "signal", "buy", "sell"])


def book(P, held, rate, least=5):
    """Daily returns of equal amounts in everything held minus the average stock, and the cost of every trade."""
    T, N = held.shape
    R = np.nan_to_num(P["OO"])
    r, cost, w = np.full(T, np.nan), np.zeros(T), np.zeros(N)
    for t in range(T):
        m = held[t].sum()
        new = held[t] / m if m >= least else np.zeros(N)
        cost[t] = rate * np.abs(new - w).sum()
        if m >= least:
            g = new @ R[t]
            r[t] = g - np.nan_to_num(P["all"][t])
            w = new * (1 + R[t]) / (1 + g)
        else:
            w = new
    return r, cost


def line(P, r, cost, span, drop_year=None):
    """After costs and before: the part of the monthly return that the universe does not explain."""
    zero = lambda x: x * 0
    gross = B.monthly(P, r, least=1)
    charged = pd.Series(cost).groupby(P["month"]).sum().reindex(gross.index).fillna(0.0)
    if drop_year:
        gross, charged = (x[x.index.year != drop_year] for x in (gross, charged))
    net = gross - charged
    a, b = B.alpha(P, net, zero(net), span), B.alpha(P, gross, zero(gross), span)
    return {"net_pct": round(a["pct"], 3), "t": round(a["t"], 2), "gross_pct": round(b["pct"], 3), "gross_t": round(b["t"], 2), "months": a["months"]}


def per_trade(P, tr, rate, span):
    """Average result of one trade: after one purchase and one sale, and against the average stock and SPY over the same sessions."""
    day = P["month"][tr.buy.to_numpy()]
    q = tr[(day >= np.datetime64(span[0])) & (day <= np.datetime64(span[1]))]
    L = lambda x: np.vstack([np.zeros((1, *x.shape[1:])), np.cumsum(np.log1p(np.nan_to_num(x)), axis=0)]) if x.ndim > 1 else np.r_[0, np.cumsum(np.log1p(np.nan_to_num(x)))]
    S, U, M = L(P["OO"]), L(P["all"]), L(P["OO"][:, P["spy"]])
    a, b, n = q.buy.to_numpy(), q.sell.to_numpy(), q.n.to_numpy()
    own = np.expm1(S[b, n] - S[a, n])
    years = (np.datetime64(span[1]) - np.datetime64(span[0])).astype(int) / 12
    return {"trades_a_year": round(len(q) / years), "sessions": round(float((b - a).mean()), 1), "own_%": round(100 * own.mean(), 3), "after_cost_%": round(100 * (own.mean() - 2 * rate), 3),
            "above_average_stock_%": round(100 * (own - np.expm1(U[b] - U[a])).mean(), 3), "above_SPY_%": round(100 * (own - np.expm1(M[b] - M[a])).mean(), 3), "winners_%": round(100 * (own > 0).mean(), 1)}


def small_account(P, held, rate, span, slots=10, draws=200):
    """At most `slots` stocks at a time, a tenth of the money each, taken at random; the rest is idle. Yearly % against SPY."""
    rng, R = np.random.default_rng(0), np.nan_to_num(P["OO"])
    t0, t1 = np.searchsorted(P["month"], np.datetime64(span[0])), np.searchsorted(P["month"], np.datetime64(span[1]), side="right")
    fresh = held & ~np.vstack([np.zeros((1, held.shape[1]), bool), held[:-1]])
    out = []
    for _ in range(draws):
        mine, v = [], 0.0
        for t in range(t0, t1):
            gone = [n for n in mine if not held[t, n]]
            mine = [n for n in mine if held[t, n]]
            new = np.where(fresh[t])[0]
            new = rng.permutation(new)[:slots - len(mine)].tolist()
            mine += new
            v += np.log1p(R[t, mine].sum() / slots - rate * (len(gone) + len(new)) / slots)
        out.append(np.expm1(v * 252 / (t1 - t0)))
    spy = np.expm1(np.log1p(R[t0:t1, P["spy"]]).sum() * 252 / (t1 - t0))
    return {"median_year_%": round(100 * float(np.median(out)), 1), "SPY_year_%": round(100 * float(spy), 1), "share_of_draws_ahead_%": round(100 * float((np.array(out) > spy).mean()))}


def news(P, feats):
    """True where a company filing became public in the 5 sessions up to and including this one."""
    d = pd.read_parquet(Path(feats) / "eightk.parquet", columns=["n", "s", "any_8k"])
    d = d[d.any_8k > 0]
    x = np.zeros(P["C"].shape, bool)
    for i in range(5):
        s = d.s.to_numpy() + i
        x[s[s < len(x)], d.n.to_numpy()[s < len(x)]] = True
    return x


def judge(d):
    p, q = d["primary"], d["confirm"]
    if p["t"] >= 3 and q["net_pct"] > 0 and d["t_without_best_year"] >= 2 and d["one_session_later"]["net_pct"] > 0:
        return "PASS"
    return "LEAD" if p["t"] >= 2 and q["net_pct"] > 0 else "FAIL"


def finish(P, d, r, cost):
    m = B.monthly(P, r, 1)
    m = m[(m.index >= PRIMARY[0]) & (m.index <= PRIMARY[1])]
    best = int((m - pd.Series(cost).groupby(P["month"]).sum().reindex(m.index)).groupby(m.index.year).sum().idxmax())
    d["best_year"], d["t_without_best_year"] = best, line(P, r, cost, PRIMARY, best)["t"]
    traded = pd.Series(cost).groupby(P["month"]).sum().reindex(m.index).mean()
    d["cost_where_it_is_zero_%"] = round(d["primary"]["gross_pct"] / (100 * traded) * d["rate_%"], 3)
    d["verdict"] = judge(d)
    return d


def dip_test(P, on, allowed, rate, extra=True):
    held, tr = positions(P, on, allowed)
    r, c = book(P, held, rate)
    d = {"rate_%": 100 * rate, "primary": line(P, r, c, PRIMARY), "confirm": line(P, r, c, CONFIRM)}
    d["one_session_later"] = line(P, *book(P, positions(P, on, allowed, 2)[0], rate), PRIMARY)
    d["stocks_held"] = round(float(held[300:].sum(1).mean()), 1)
    d["per_trade"] = {s: per_trade(P, tr, rate, x) for s, x in (("primary", PRIMARY), ("confirm", CONFIRM))}
    if extra:
        d["ten_slots"] = {s: small_account(P, held, rate, x) for s, x in (("primary", PRIMARY), ("confirm", CONFIRM))}
    return finish(P, d, r, c)


def weekly_test(P, rate):
    when = B.last_sessions(P, "W")
    prof = pd.read_parquet(k.DATA / "stock_profile.parquet", columns=["symbol", "sector"]).drop_duplicates("symbol").set_index("symbol").sector
    sector = prof.reindex(P["symbols"]).to_numpy()
    X = np.full((len(when), len(sector)), np.nan)
    for j, s in enumerate(when):
        if s < 5:
            continue
        x = np.where(P["member"][s], P["TRC"][s] / P["TRC"][s - 5] - 1, np.nan)
        g = pd.Series(x).groupby(sector)
        X[j] = -(x - g.transform("mean").where(g.transform("count") >= 10)).to_numpy()
    def books(late):
        r, c = B.level_book(P, X, np.minimum(when + late, len(P["dates"]) - 2))
        return r, c * rate / B.COST
    (r, c), (r1, c1) = books(0), books(1)
    def show(r, c, span, drop=None):
        if drop:
            r, c = r[r.index.year != drop], c[c.index.year != drop]
        net = r - c.reindex(r.index).fillna(0)
        a, b = B.alpha(P, net, net * 0, span), B.alpha(P, r, r * 0, span)
        return {"net_pct": round(a["pct"], 3), "t": round(a["t"], 2), "gross_pct": round(b["pct"], 3), "gross_t": round(b["t"], 2), "months": a["months"]}
    d = {"rate_%": 100 * rate, "primary": show(r, c, PRIMARY), "confirm": show(r, c, CONFIRM), "one_session_later": show(r1, c1, PRIMARY)}
    m = (r - c)[(r.index >= PRIMARY[0]) & (r.index <= PRIMARY[1])]
    d["best_year"] = int(m.groupby(m.index.year).sum().idxmax())
    d["t_without_best_year"] = show(r, c, PRIMARY, d["best_year"])["t"]
    d["cost_where_it_is_zero_%"] = round(d["primary"]["gross_pct"] / (100 * c[(c.index >= PRIMARY[0]) & (c.index <= PRIMARY[1])].mean()) * 100 * rate, 3)
    d["verdict"] = judge(d)
    return d


def load(folder):
    k.OUT = Path(folder)
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))
    return P


def main(out, panel, feats, panel2=None, feats2=None):
    warnings.filterwarnings("ignore")
    res = {}
    P = load(panel)
    on, filed = dips(P["C"].astype(float)), news(P, feats)
    everything = np.ones_like(on)
    res["V1"] = dip_test(P, on, everything, 0.0005)
    res["V2"] = dip_test(P, on, ~filed, 0.0005)
    res["V1_with_news"] = {**dip_test(P, on, filed, 0.0005, False), "verdict": "information"}
    res["V3"] = weekly_test(P, 0.0005)
    if panel2:
        del P
        P = load(panel2)
        on, filed = dips(P["C"].astype(float)), news(P, feats2)
        res["V4"] = dip_test(P, on, ~filed, 0.0015)
        res["V4_with_news"] = {**dip_test(P, on, filed, 0.0015, False), "verdict": "information"}
    for i, d in res.items():
        print(i, d["verdict"], json.dumps(d), flush=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
