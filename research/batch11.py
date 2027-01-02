"""Batch 11: three dates on which large funds have to trade. Rules: PROTOCOL-batch11.md.

Run: SIGNAL_DATA_DIR=<folder with the parquet files> python batch11.py [out.json]      (a few seconds)
Writes out.json and, next to it, x1.csv, x2.csv and x3.csv: dates, signals, dividends and numbers of every month.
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
PRIMARY_END, CONFIRM, END = "2022-12", "2023-01", "2026-11"


def table(name, columns, where="true"):
    t = duckdb.sql(f"select cast(report_date as date) d, {columns} from '{DATA / name}.parquet' where {where}").df()
    return t.assign(d=pd.to_datetime(t.d)).sort_values("d")


def load():
    px = table("stock_prices", "symbol, open::double o, close::double c", "symbol in ('SPY', 'TLT') and open > 0 and close > 0")
    O, C = (px.pivot(index="d", columns="symbol", values=v)[["SPY", "TLT"]] for v in "oc")
    O, C = O[C.SPY.notna()], C[C.SPY.notna()]
    dv = table("stock_dividend_events", "symbol, amount::double a", "symbol in ('SPY', 'TLT')")
    D = dv.pivot_table(index="d", columns="symbol", values="a", aggfunc="sum").reindex(C.index)[["SPY", "TLT"]].fillna(0.0)
    y = table("daily_treasury_yield", "bc_3month::double y3, bc_10year::double y10").set_index("d")          # 0.05 for 5%
    return O, C, D, cash_on(C.index, y.y3.dropna()), y.y3.dropna(), y.y10.dropna()


def cash_on(day, y3):
    rate = np.r_[np.nan, y3.to_numpy()][y3.index.searchsorted(day)]         # the last yield dated before the session
    return rate * np.r_[np.nan, np.diff(day) / np.timedelta64(1, "D")] / 365


def months(day, first):
    """(month, row of its first session, row of its last session) from the month `first` to the end of CONFIRM."""
    rows = pd.Series(range(len(day))).groupby(day.to_period("M")).agg(["first", "last"])
    return list(rows.loc[first:END].itertuples(name=None))


def x1(O, C, D, cash, n=5, back=0, move_start=True):
    """Signal at the close before the last n sessions, trade over those n. `back` moves the dates that many sessions earlier."""
    day, o, c, d, g = C.index, O.to_numpy(), C.to_numpy(), D.to_numpy(), ((C + D) / C.shift(1)).to_numpy()
    out = []
    for m, a, T in months(day, "2002-08"):
        a, buy, T = a - back * move_start, T - back - n + 1, T - back
        p = g[a:buy].prod(axis=0)
        div = d[buy + 1:T + 1].sum(axis=0)                                  # not the one of the day of purchase
        r = (c[T] + div) / o[buy] - 1
        lag = np.sign(p[1] - p[0])                                          # +1: SPY lagged, -1: TLT lagged, 0: a tie, no trade
        own = {1: r[0], -1: r[1]}.get(lag, np.nan)
        out.append({"month": m, "signal_from": day[a], "signal_day": day[buy - 1], "buy_day": day[buy], "sell_day": day[T],
                    "product_SPY": p[0], "product_TLT": p[1], "SPY_lagged": lag, "signal_dividends_SPY": d[a:buy, 0].sum(),
                    "signal_dividends_TLT": d[a:buy, 1].sum(), "window_dividends_SPY": div[0], "window_dividends_TLT": div[1],
                    "window_SPY": r[0], "window_TLT": r[1], "cash": cash[buy + 1:T + 1].sum(), "laggard": own,
                    "judged": 0.0 if lag == 0 else own - r.mean() - 2 * COST})
    return pd.DataFrame(out).set_index("month")


def note_return(c, y, g):
    """One day of a 10-year note issued at par at yield c and priced at yield y, g years later (arrays)."""
    c, y, g, k = c[:, None], y[:, None], g[:, None], np.arange(1, 21)
    return (c / 2 * (1 + y / 2) ** (-2 * (k / 2 - g))).sum(axis=1) + ((1 + y / 2) ** (-2 * (10 - g)))[:, 0] - 1


def x2a(y10, y3, n=5):
    day, y, cash = y10.index, y10.to_numpy(), cash_on(y10.index, y3)
    r = np.r_[np.nan, note_return(y[:-1], y[1:], np.diff(day) / np.timedelta64(1, "D") / 365.25)]
    above = lambda i, T: (1 + r[i:T + 1]).prod() - 1 - cash[i:T + 1].sum()
    return pd.DataFrame([{"month": m, "A_first_day": day[T - n + 1], "A_last_day": day[T], "A_cash": cash[T - n + 1:T + 1].sum(),
                          "A_window": above(T - n + 1, T), "A_month": above(a, T)} for m, a, T in months(day, "1990-02")]).set_index("month")


def x2b(O, C, D, cash, n=5):
    x, g = x1(O, C, D, cash, n), ((C + D) / C.shift(1)).TLT.to_numpy()
    month = [g[a:T + 1].prod() - 1 - cash[a:T + 1].sum() for _, a, T in months(C.index, "2002-08")]
    return pd.DataFrame({"B_buy_day": x.buy_day, "B_sell_day": x.sell_day, "B_cash": x.cash, "B_window_dividends": x.window_dividends_TLT,
                         "B_window": x.window_TLT - 2 * COST - x.cash, "B_month": month})


def x3(O, C, D, lo=15, hi=21):
    """One row per event: the Friday dated lo to hi against all other sessions of its month."""
    s = pd.DataFrame({"night": (O.SPY + D.SPY) / C.SPY.shift(1) - 1, "day": C.SPY / O.SPY - 1}).assign(gap=lambda t: t.night - t.day)
    out = []
    for m, a, T in months(C.index, "1996-02"):
        g = s.iloc[a:T + 1]
        event = (g.index.dayofweek == 4) & (g.index.day >= lo) & (g.index.day <= hi)
        if event.any():                                                     # else the market was closed that day
            f, rest = g[event].iloc[0], g[~event].mean(skipna=False)
            out.append({"month": m, "event_day": f.name, "dividend": D.SPY[f.name], "other_sessions": (~event).sum(), "night": f.night, "day": f.day,
                        "gap": f.gap, "other_gap": rest.gap, "night_above": f.night - rest.night, "day_above": f.day - rest.day, "judged": f.gap - rest.gap - 4 * COST})
    return pd.DataFrame(out).set_index("month")


def t5_holds(c):
    """Sessions on which rule T5 of batch 8 holds SPY: decided at the close before, traded at the open."""
    up, dn = (v.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean() for v in (c.diff(), -c.diff()))
    rsi = (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100)
    buy, sell = (rsi < 10) & (c > c.rolling(200).mean()), c > c.rolling(5).mean()
    state = np.zeros(len(c), bool)
    for t in range(200, len(c)):
        state[t] = not sell.iloc[t] if state[t - 1] else buy.iloc[t]
    return np.r_[False, state[:-1]]


def mean_t(x):
    return {"mean_%": 100 * x.mean(), "t": x.mean() / (x.std(ddof=1) / np.sqrt(x.count())), "n": x.count()}         # without the empty months


def regress(y, x):
    """y on x with an intercept: the intercept (as the mean), the slope, and the ordinary t of both."""
    ok = y.notna() & x.notna()
    y, X = y[ok].to_numpy(), np.column_stack([np.ones(ok.sum()), x[ok]])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    t = b / np.sqrt(e @ e / (len(y) - 2) * np.diag(np.linalg.inv(X.T @ X)))
    return {"mean_%": 100 * b[0], "t": t[0], "n": len(y), "slope": b[1], "slope_t": t[1], "average_window_%": 100 * y.mean()}


fit_a, fit_b = (lambda x: regress(x.A_window, x.A_month)), (lambda x: regress(x.B_window, x.B_month))
primary = lambda x: x.loc[:PRIMARY_END]
both = lambda x, f=mean_t: {"primary": f(primary(x)), "confirm": f(x.loc[CONFIRM:])}
years = lambda s: {int(k): {"sum_%": 100 * v.sum(), "n": len(v)} for k, v in s.dropna().groupby(s.dropna().index.year)}
best_year = lambda s: s.groupby(s.index.year).sum().idxmax()
at_least = lambda r, t: r | {"pass": r["t"] >= t}


def first_lines(j, unused):
    """The lines that X1 and X3 have in common, and whether they are enough for a LEAD."""
    p, conf, top = primary(j), mean_t(j.loc[CONFIRM:]), best_year(primary(j))
    lines = {"primary, t >= 3.0": at_least(mean_t(p), 3), "confirm, above zero": conf | {"pass": conf["mean_%"] > 0},
             "years not used, t >= 1.0": at_least(mean_t(j[unused]), 1), f"primary without {top}, t >= 2.0": at_least(mean_t(p[p.index.year != top]), 2)}
    return lines, mean_t(p)["t"] >= 2 and conf["mean_%"] > 0


def judge_x1(O, C, D, cash):
    x = x1(O, C, D, cash)
    j, p = x.judged, primary(x)
    lines, lead = first_lines(j, j.index >= pd.Period("2023-04"))
    lines |= {f"primary, {n} sessions, t >= 1.5": at_least(mean_t(primary(x1(O, C, D, cash, n)).judged), 1.5) for n in (3, 7)}
    way = regress(p.window_SPY - p.window_TLT, p.SPY_lagged)
    lines["primary, slope of the direction, t >= 2.0"] = at_least({"mean_%": 100 * way["slope"], "t": way["slope_t"], "n": way["n"]}, 2)
    t5 = pd.Series(t5_holds(C.SPY) * 1.0, C.index).rolling(5).max()[x.sell_day].to_numpy() > 0            # on any session of the window
    fixed = D.copy()
    fixed.loc["2012-11-01", "TLT"] += 0.26
    nov = {k: x1(O, C, v, cash).loc["2012-11", ["product_SPY", "product_TLT", "SPY_lagged", "judged"]].to_dict() for k, v in (("data", D), ("with_dividend", fixed))}
    info = {"10_sessions_earlier": both(x1(O, C, D, cash, back=10).judged), "10_sessions_earlier_signal_from_the_first": both(x1(O, C, D, cash, back=10, move_start=False).judged),
            "quarter_ends": both(j[j.index.month % 3 == 0]), "trade_above_cash": both((x.laggard - 2 * COST - x.cash).mask(x.SPY_lagged == 0, 0.0)),
            "without_months_with_T5": both(j[~t5]), "months_SPY_lagged": (x.SPY_lagged > 0).sum(), "ties": (x.SPY_lagged == 0).sum(), "november_2012": nov, "years": years(j)}
    return x, lines, lead, {"left_out": j.isna().sum()} | info


def judge_x2(O, C, D, cash, y3, y10):
    a, b = x2a(y10, y3), x2b(O, C, D, cash)
    p, top, early, late = primary(a), best_year(primary(a).A_window), fit_b(primary(b)), fit_b(b.loc[CONFIRM:])
    lines = {"A primary, t >= 3.0": at_least(fit_a(p), 3), "B primary, t >= 2.0": at_least(early, 2), "A from January 2019, t >= 1.0": at_least(fit_a(a.loc["2019-01":]), 1),
             "B confirm, intercept and average window above zero": late | {"pass": late["mean_%"] > 0 and late["average_window_%"] > 0},
             "A primary, 3 sessions, t >= 1.5": at_least(fit_a(primary(x2a(y10, y3, 3))), 1.5), "A primary, 7 sessions, t >= 1.5": at_least(fit_a(primary(x2a(y10, y3, 7))), 1.5),
             f"A primary without {top}, t >= 2.0": at_least(fit_a(p[p.index.year != top]), 2)}
    calm = lambda x: x[~x.index.year.isin([2008, 2020, 2022])]
    info = {"left_out": {"A": a.isna().any(axis=1).sum(), "B": b.isna().any(axis=1).sum()}, "A_confirm": fit_a(a.loc[CONFIRM:]),
            "last_session_A": both(x2a(y10, y3, 1), fit_a), "last_session_B": both(x2b(O, C, D, cash, 1), fit_b),
            "without_2008_2020_2022_A": both(calm(a), fit_a), "without_2008_2020_2022_B": both(calm(b), fit_b),
            "window_alone_A": both(a.A_window), "window_alone_B": both(b.B_window), "years_A": years(a.A_window), "years_B": years(b.B_window)}
    return a.join(b), lines, fit_a(p)["t"] >= 2 and early["mean_%"] > 0 and late["mean_%"] > 0, info


def judge_x3(O, C, D):
    x = x3(O, C, D)
    j, year, night, day = x.judged, x.index.year, both(x.night_above), both(x.day_above)
    lines, lead = first_lines(j, (year <= 2002) | (year >= 2022))
    lines["primary, night above its month"] = night["primary"] | {"pass": night["primary"]["mean_%"] > 0}
    lines["primary, day below its month"] = day["primary"] | {"pass": day["primary"]["mean_%"] < 0}
    quarter, zero = j.index.month % 3 == 0, 100 * primary(j).mean() + 400 * COST
    info = {"left_out": j.isna().sum(), "market_closed": [str(m) for m, *_ in months(C.index, "1996-02") if m not in x.index],
            "quarter_months": both(j[quarter]), "other_months": both(j[~quarter]), "night_alone": night, "day_alone": day,
            "second_friday": both(x3(O, C, D, 8, 14).judged), "primary_from_2001": mean_t(primary(j).loc["2001-01":]),
            "zero_at_cost_of_%": {"full_switch": zero, "each_trade": zero / 4}, "years": years(j)}
    return x, lines, lead, info


def main(out="batch11.json"):
    O, C, D, cash, y3, y10 = load()
    res = {}
    for name, (rows, lines, lead, info) in {"X1": judge_x1(O, C, D, cash), "X2": judge_x2(O, C, D, cash, y3, y10), "X3": judge_x3(O, C, D)}.items():
        verdict = "PASS" if all(v["pass"] for v in lines.values()) else "LEAD" if lead else "FAIL"
        res[name] = {"verdict": verdict, "lines": lines, "information": info}
        rows.to_csv(Path(out).with_name(name.lower() + ".csv"), date_format="%Y-%m-%d")
        print(name, verdict, *(f"  {k}: {v['mean_%']:.3f}%  t {v['t']:.2f}  n {v['n']}  {'yes' if v['pass'] else 'no'}" for k, v in lines.items()), sep="\n")
    Path(out).write_text(json.dumps(res, indent=1, default=lambda v: v.item()) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
