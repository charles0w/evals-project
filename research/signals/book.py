"""Batch 6 test engine: what a signal earns as a book of stocks. Rules live in ../PROTOCOL-batch6.md.

A signal row (n, s, value) was public before the open of session s+1, and is bought at that open. Two kinds:

  level  a value every stock has (profitability). Once a month, or once a week, buy the top fifth and
         sell short the bottom fifth, equal weights, and hold until the next time.
  event  something that happens to one stock (an insider buys). Hold every stock with an event in the last
         K sessions, equal weights, against the average stock of the universe.

Both give one return per month. The result is the part that the universe's own return does not explain
(the intercept of a straight-line fit), with its ordinary t. Nothing here looks at more than one signal at a time.
"""
import numpy as np
import pandas as pd

import core as k

COST = 0.0005                                       # each purchase or sale, as a share of its value


def prepare():
    """The panel, plus: tradable (member, and at least $5 as it traded) and open-to-open returns."""
    P, _ = k.load()
    O = P["TRO"].astype(float)
    last = pd.DataFrame(P["TRC"].astype(float)).ffill(limit=5).to_numpy()
    P["OO"] = np.full(O.shape, np.nan)              # OO[t] = from the open of t to the open of t+1
    P["OO"][:-1] = np.where(np.isfinite(O[1:]), O[1:], last[1:]) / O[:-1] - 1      # a stock that stops trading ends at its last close
    P["OO"][np.abs(P["OO"]) > 3] = np.nan           # a broken price, not a return
    P["ok"] = P["member"] & (k.traded_open(P) >= 5) & np.isfinite(P["OO"])
    P["month"] = P["dates"].astype("datetime64[M]")
    P["all"] = np.array([r[m].mean() if m.any() else np.nan for r, m in zip(P["OO"], P["ok"])])
    return P


def last_sessions(P, every="M"):
    """The last session of each month ("M") or week ("W"), leaving out the unfinished last one."""
    day = P["dates"]
    key = day.astype("datetime64[M]") if every == "M" else (day.astype(int) + 3) // 7       # weeks start on Monday
    return np.where(key[1:] != key[:-1])[0]


def as_known(P, rows, col, when, age):
    """Each stock's latest value at the sessions `when`, if it is at most `age` sessions old."""
    out = np.full((len(when), len(P["symbols"])), np.nan)
    rows = rows[["n", "s", col]].dropna().sort_values("s")
    for n, g in rows.groupby("n"):
        i = np.searchsorted(g.s.to_numpy(), when, side="right") - 1
        good = (i >= 0) & (when - g.s.to_numpy()[np.maximum(i, 0)] <= age)
        out[good, n] = g[col].to_numpy()[i[good]]
    return out


def level_book(P, X, when, tail=0.2, least=20):
    """Monthly returns and trading cost of: long the top fifth of X, short the bottom fifth. X is [when x stock]."""
    T, N = P["OO"].shape
    r, cost, held = np.full(T, np.nan), np.zeros(T), np.zeros(N)
    for j, s in enumerate(when):
        a, z = s + 1, (when[j + 1] + 1 if j + 1 < len(when) else min(s + 1 + int(np.median(np.diff(when))), T - 1))
        if a >= T - 1:
            break
        x = np.where(P["ok"][a], X[j], np.nan)
        good = np.where(np.isfinite(x))[0]
        m = int(len(good) * tail)
        new = np.zeros(N)
        if m >= least:
            order = good[np.lexsort((P["jitter"][good], x[good]))]          # ties are broken at random, the same way each time
            new[order[-m:]], new[order[:m]] = 1 / m, -1 / m
            w = new.copy()
            for t in range(a, z):                                           # let the positions drift, as a real book would
                R = np.nan_to_num(P["OO"][t])
                r[t] = w @ R
                w = w * (1 + R)
            cost[a] = COST * np.abs(new - held).sum()
        else:
            w, cost[a] = new, COST * np.abs(held).sum()
        held = w
    return monthly(P, r), monthly(P, np.where(np.isfinite(r), cost, np.nan))


def event_book(P, rows, K, least=5):
    """Monthly returns and cost of holding every stock with an event in the last K sessions, minus the universe.
    rows needs n and s, and may have side: +1 bought, -1 sold short (then its return counts the other way round)."""
    T, N = P["OO"].shape
    on = np.zeros((T + K + 2, N), np.int8)
    side = rows["side"].to_numpy() if "side" in rows else np.ones(len(rows))
    for s, n, d in sorted(zip(rows.s.to_numpy(int), rows.n.to_numpy(int), side)):
        on[s + 1:s + 1 + K, n] = d                                          # a newer event replaces an older one
    on = np.where(P["ok"], on[:T], 0)
    count = np.abs(on).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (on * (np.nan_to_num(P["OO"]) - np.nan_to_num(P["all"])[:, None])).sum(1) / count
    r[count < least] = np.nan
    return monthly(P, r), monthly(P, np.where(np.isfinite(r), 2 * COST / K, np.nan))


def monthly(P, r, least=10):
    """Sum per calendar month, for months with at least `least` sessions of data."""
    g = pd.Series(r).groupby(P["month"]).agg(["sum", "count"])
    return g["sum"][g["count"] >= least]


def alpha(P, r, cost, span, factors=None):
    """Average monthly return in % that the universe does not explain, its plain t, and the same after costs."""
    r = r[(r.index >= np.datetime64(span[0], "M")) & (r.index <= np.datetime64(span[1], "M"))]
    if len(r) < 24:
        return None
    X = pd.DataFrame({"one": 1.0, "all": monthly(P, P["all"]).reindex(r.index)})
    for name, f in (factors or {}).items():
        X[name] = f.reindex(r.index)
    X = X.fillna(0.0)
    inv = np.linalg.pinv(X.T.to_numpy() @ X.to_numpy())
    b = inv @ X.T.to_numpy() @ r.to_numpy()
    e = r.to_numpy() - X.to_numpy() @ b
    se = np.sqrt(e @ e / (len(r) - X.shape[1]) * inv[0, 0])
    c = cost.reindex(r.index).mean()
    return {"pct": 100 * b[0], "t": b[0] / se, "net_pct": 100 * (b[0] - np.sign(b[0]) * c), "cost_pct": 100 * c, "beta": b[1], "months": len(r)}
