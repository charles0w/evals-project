"""Batch 8: six popular rules for when to hold the market. Rules: PROTOCOL-batch8.md.

Run: SIGNAL_DATA_DIR=<folder with the parquet files> python batch8.py [out.json]      (a few seconds)
"""
import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
COST = 0.0002                                                  # each purchase or sale, as a share of its value
SPLIT, END = "2023-01", "2026-11"
FUNDS = ["SPY", "TLT", "GLD", "DBC"]


def load():
    q = f"""select symbol, cast(report_date as date) d, open::double o, close::double c from '{DATA / 'stock_prices.parquet'}'
            where symbol in {tuple(FUNDS)} and close > 0 and open > 0"""
    px = duckdb.sql(q).df().assign(d=lambda t: pd.to_datetime(t.d))
    O, C = (px.pivot(index="d", columns="symbol", values=v)[FUNDS] for v in "oc")
    keep = C.SPY.notna()
    O, C = O[keep], C[keep]
    dv = duckdb.sql(f"""select symbol, cast(report_date as date) d, sum(amount::double) a from '{DATA / 'stock_dividend_events.parquet'}'
            where symbol in {tuple(FUNDS)} group by all""").df().assign(d=lambda t: pd.to_datetime(t.d))
    D = dv.pivot(index="d", columns="symbol", values="a").reindex(C.index).reindex(columns=FUNDS).fillna(0.0)
    y = duckdb.sql(f"select cast(report_date as date) d, bc_3month::double y from '{DATA / 'daily_treasury_yield.parquet'}'").df()
    y = y.assign(d=lambda t: pd.to_datetime(t.d)).set_index("d").y.sort_index().ffill()
    day = C.index
    days = np.r_[1, np.diff(day) / np.timedelta64(1, "D")]
    cash = pd.Series(y.reindex(day.union(y.index)).ffill().shift(1).reindex(day).to_numpy() * days / 365, day)                # stored as 0.05 for 5%
    # total-return index at the close, and at the open of the same day (the dividend belongs to whoever held overnight)
    gross = (C + D) / C.shift(1)
    I = gross.fillna(1.0).cumprod().where(C.notna())
    return O, C, D, I, cash


def month_ends(day):
    m = day.to_period("M")
    return np.where(m[1:] != m[:-1])[0]


def run(W, O, C, D, cash, drift=True):
    """Daily returns of a book. W: {row t: target weights, decided at the close of t, traded at the open of t+1}."""
    night = ((O + D) / C.shift(1) - 1).fillna(0.0).to_numpy()
    day = (C / O - 1).fillna(0.0).to_numpy()
    w, out, traded = np.zeros(W.shape[1]), np.full(len(W), np.nan), np.zeros(len(W))
    target = W.to_numpy()
    started = False
    for t in range(1, len(W)):
        g = w @ night[t] + (1 - w.sum()) * cash.iloc[t]                  # cash earns its day overnight
        w = w * (1 + night[t]) / (1 + g)
        cost = 0.0
        if np.isfinite(target[t - 1]).all():
            traded[t] = np.abs(target[t - 1] - w).sum()
            cost, w, started = COST * traded[t], target[t - 1].copy(), True
        h = w @ day[t]
        w = w * (1 + day[t]) / (1 + h)
        if started:
            out[t] = (1 + g) * (1 - cost) * (1 + h) - 1
    return pd.Series(out, W.index), pd.Series(traded, W.index)


def targets(I, cash, M):
    """Every rule's target weights at each month end, NaN elsewhere (no trade)."""
    day, me = I.index, I.iloc[M]
    bill = (1 + cash).cumprod().iloc[M]
    blank = lambda: pd.DataFrame(np.nan, index=day, columns=FUNDS)

    def put(rows):
        W = blank()
        W.iloc[M] = rows.reindex(columns=FUNDS).to_numpy()
        return W

    def t1(n):
        avg = me.SPY.rolling(n).mean()
        return put(pd.DataFrame({"SPY": (me.SPY > avg).astype(float).where(avg.notna())}).assign(TLT=0.0, GLD=0.0, DBC=0.0).where(avg.notna()))

    def beat(n, f):
        r, b = me[f] / me[f].shift(n) - 1, bill / bill.shift(n) - 1
        return r, b, r.notna().all(axis=1)

    def t2(n):
        r, b, ok = beat(n, FUNDS)
        return put((r.gt(b, axis=0) / 4.0).where(ok))

    def t3(n):
        f = FUNDS[:3]
        r, b, ok = beat(n, f)
        best = r.where(ok, -9).to_numpy().argmax(1)
        w = pd.DataFrame(np.eye(3)[best], index=me.index, columns=f).mul((r.max(axis=1) > b).astype(float), axis=0)
        return put(w.assign(DBC=0.0).where(ok))

    def t4(n):
        f = FUNDS[:3]
        v = 1 / (I[f] / I[f].shift(1) - 1).rolling(n).std().iloc[M]
        ok = v.notna().all(axis=1)
        return put(v.div(v.sum(axis=1), axis=0).assign(DBC=0.0).where(ok))

    def mix(f):
        ok = me[f].notna().all(axis=1)
        return put(pd.DataFrame({x: (1 / len(f) if x in f else 0.0) for x in FUNDS}, index=me.index).where(ok))
    return t1, t2, t3, t4, mix


def rsi2(I, C, low):
    """In or out at every close: in when RSI(2) < low above the 200-day average, out after a close above the 5-day one."""
    c = C.SPY                                                               # traders use the plain price here
    ch = c.diff()
    a = {"alpha": 1 / 2, "adjust": False}                                   # Wilder's smoothing
    up, dn = ch.clip(lower=0).ewm(**a).mean(), (-ch.clip(upper=0)).ewm(**a).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = rsi.fillna(100)
    long_, short_ = c.rolling(200).mean(), c.rolling(5).mean()
    on, state = np.full(len(c), np.nan), 0.0
    for t in range(200, len(c)):
        new = 1.0 if state == 0 and rsi.iloc[t] < low and c.iloc[t] > long_.iloc[t] else 0.0 if state == 1 and c.iloc[t] > short_.iloc[t] else state
        if new != state or t == 200:
            on[t] = new
        state = new
    return pd.DataFrame({"SPY": on, "TLT": on * 0, "GLD": on * 0, "DBC": on * 0}, index=c.index)


def monthly(r, cash):
    """Return above cash per calendar month."""
    ok = r.notna()
    g = lambda x: (1 + x[ok]).groupby(x.index[ok].to_period("M")).prod() - 1
    return g(r) - g(cash)


def fit(a, b, lo, hi):
    j = a.index.intersection(b.index)
    j = j[(j >= lo) & (j <= hi)]
    y, x = a[j].to_numpy(), b[j].to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ coef
    se = np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[0, 0])
    return {"pct": round(float(100 * coef[0]), 3), "t": round(float(coef[0] / se), 2), "beta": round(float(coef[1]), 2), "months": len(j), "from": str(j[0])}


def fall(r):
    v = (1 + r.dropna()).cumprod()
    return round(float(100 * (v / v.cummax() - 1).min()), 1)


def main(out="batch8.json"):
    O, C, D, I, cash = load()
    M = month_ends(C.index)
    t1, t2, t3, t4, mix = targets(I, cash, M)
    spy = mix(["SPY"])
    plan = {"T1": ([t1(n) for n in (10, 8, 12)], spy), "T2": ([t2(n) for n in (12, 9, 15)], mix(FUNDS)),
            "T3": ([t3(n) for n in (12, 9, 15)], mix(FUNDS[:3])), "T4": ([t4(n) for n in (60, 40, 90)], mix(FUNDS[:3])),
            "T5": ([rsi2(I, C, n) for n in (10, 5, 15)], spy), "T6": (None, spy)}
    res = {}
    for name, (rules, base) in plan.items():
        b, _ = run(base, O, C, D, cash)
        if rules is None:                                                   # T6: close to open, two trades a day
            night = ((O.SPY + D.SPY) / C.SPY.shift(1) - 1)
            r, traded = (1 + night) * (1 - COST) ** 2 - 1, pd.Series(2.0, night.index)
            gross, near, held = night, [], pd.Series(0.5, night.index)
        else:
            r, traded = run(rules[0], O, C, D, cash)
            near = [run(w, O, C, D, cash)[0] for w in rules[1:]]
            gross = (1 + r) * (1 + COST * traded) - 1
            held = rules[0].ffill().shift(1).sum(axis=1).where(r.notna())
        m, mb = monthly(r, cash), monthly(b, cash)
        start = r.first_valid_index()
        if rules and start != C.index[C.index.to_period("M") == start.to_period("M")][0]:
            m = m[1:]                                                       # started in the middle of a month
        first = m.index[0]
        d = {"primary": fit(m, mb, first, "2022-12"), "confirm": fit(m, mb, SPLIT, END),
             "before_costs": {"primary": fit(monthly(gross, cash), mb, first, "2022-12"), "confirm": fit(monthly(gross, cash), mb, SPLIT, END)},
             "t_other_settings": [fit(monthly(x, cash), mb, first, "2022-12")["t"] for x in near]}
        span = (r.index >= str(first)) & (r.index < "2026-12-01") & r.notna() & b.notna()
        share = float(held[span].mean())
        same = (share * b + (1 - share) * cash)[span]
        yr = lambda x: [round(float(v), 1) for v in (100 * ((1 + x).prod() ** (252 / len(x)) - 1), 100 * x.std() * np.sqrt(252))]
        d["whole_period"] = {"return_and_volatility_%": yr(r[span]), "comparison": yr(b[span]), "comparison_same_amount": yr(same), "average_held": round(share, 2),
                             "worst_fall_%": fall(r[span]), "worst_fall_comparison_same_amount_%": fall(same), "worst_fall_comparison_%": fall(b[span]),
                             "value_traded_per_year": round(float(traded[span].mean() * 252), 1)}
        p, q = d["primary"], d["confirm"]
        good = q["pct"] > 0
        if name == "T5":                                                    # the rule was published in 2008, tuned on the years before
            d["before_and_after_publication"] = {f"{lo} to {hi}": fit(m, mb, lo, hi) for lo, hi in ((str(first), "2008-12"), ("2009-01", "2022-12"), ("2009-01", END))}
        d["verdict"] = "PASS" if p["t"] >= 2.7 and good and all(t >= 1.5 for t in d["t_other_settings"]) else "LEAD" if p["t"] >= 2 and good else "FAIL"
        res[name] = d
        print(name, p, "|", q, d["t_other_settings"], d["verdict"], d["whole_period"])
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
