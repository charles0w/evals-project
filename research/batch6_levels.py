"""Batch 6, final numbers for the level signals: Part B, the three control books and the level claims of Part E.

Rules: PROTOCOL-batch6.md. Engine: signals/book.py, unchanged. Once a month buy the top fifth and sell short the
bottom fifth; the result is the part of the monthly return that the universe does not explain.

Run: SIGNAL_OUT_DIR=<panel> SIGNAL_DATA_DIR=<raw tables> SIGNAL_FEATURES=<signal tables> python batch6_levels.py [out.json]
Takes about a minute and 2 GB.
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

F = Path(os.environ.get("SIGNAL_FEATURES", "features"))
END, CONFIRM = "2022-12", ("2023-01", "2026-11")
BOOKS = {"size": "size", "mom_12_1": "momentum", "idio_vol_60d": "volatility"}
EXPECTED = {"B1": -1, "B2": 1, "B3": 1, "B4": 1, "B5": 1, "B6": -1, "B7": 1, "B8": 1,
            "overnight_12m": 1, "same_month": 1, "reversal_1m": -1, "near_high": 1, "idio_vol_60d": -1, "max5": -1, "earnings_yield": 1,
            "f_score_partial": 1, "net_buy_ratio_90d": 1, "cong_net_members_90d": 1, "breadth_change": 1}
CHOICES = {
    "all": ["Tradable is checked on the day of the purchase: in the universe of that day, open of at least $5 as traded.",
            "The two sides are bought once and not reset against each other during the month ('hold without touching').",
            "pct and t are top minus bottom. net_pct is what a trader earns who goes the EXPECTED way, after costs.",
            "First month: the month after the first month end with at least 300 tradable stocks that have a value, not before 2006-01.",
            "Long side: the fifth that is expected to win, against the universe's daily average."],
    "B3": ["Average of the known ranks when three or four are known."],
    "B5": ["Both ranks must be known."],
    "B7": ["Whole groups, not fifths: all dividend-month stocks against all others with an ex-date in the 12 months before.",
           "One month later the stocks are just past their dividend, so the sign turns. That hurdle says little here."],
    "B8": ["'The same sessions' = the last 252 sessions, the only ones the rule names."],
    "idio_vol_60d": ["This is the volatility book itself, so that book is left out of the last hurdle."],
    "f_score_partial": ["Many equal values: one random draw of the ties, as the rules say."],
    "net_buy_ratio_90d": ["A value counts for 260 sessions, as in Part D. Half the stocks tie at -1: another draw of the ties moves t by up to 0.7."],
    "cong_net_members_90d": ["A value counts for 260 sessions. Most values are 0: another draw of the ties moves t by up to 0.8."],
    "breadth_change": ["A value counts for 65 sessions (quarterly filings)."]}


def sector_rank(P, M, X, sector):
    """Percentile rank among the tradable stocks of the same sector, for sectors with at least 10 values."""
    out = np.full(X.shape, np.nan)
    for j, s in enumerate(M):
        d = pd.DataFrame({"x": np.where(P["ok"][s + 1], X[j], np.nan), "sector": sector}).dropna().groupby("sector").x
        n = d.transform("count")
        r = ((d.rank() - 0.5) / n - 0.5)[n >= 10]
        out[j, r.index] = r
    return out


def signals(P, M):
    """Every signal as a table [month end x stock]."""
    def get(table, col, age):
        rows = pd.read_parquet(F / f"{table}.parquet", columns=["n", "s", col])
        return B.as_known(P, rows[rows.s.isin(M)] if table == "prices" else rows, col, M, age)
    label = pd.read_parquet(k.DATA / "stock_profile.parquet", columns=["symbol", "sector"]).drop_duplicates("symbol").set_index("symbol").sector
    sector = label.replace("", np.nan).reindex(P["symbols"]).to_numpy(object)
    account = lambda c: sector_rank(P, M, get("accounts", c, 30), sector)
    call = lambda c: sector_rank(P, M, get("calls", c, 100), sector)
    X = {"B1": account("share_growth"), "B2": account("operating_profitability"), "B4": call("similarity"), "B6": call("tone_gap"),
         "B5": (call("tone_mgmt") + call("numbers_share")) / 2}
    four = np.stack([X["B2"], -X["B1"], -account("accruals"), -account("asset_growth")])
    known = np.isfinite(four).sum(0)
    X["B3"] = np.where(known >= 3, np.nansum(four, 0) / np.maximum(known, 1), np.nan)
    for c in ("overnight_12m", "same_month", "reversal_1m", "near_high", "idio_vol_60d", "max5", "mom_12_1"):
        X[c] = get("prices", c, 0)
    X["earnings_yield"], X["f_score_partial"] = get("accounts", "earnings_yield", 30), get("accounts", "f_score_partial", 30)
    X["net_buy_ratio_90d"] = get("insider", "net_buy_ratio_90d", 260)
    X["cong_net_members_90d"] = get("congress", "cong_net_members_90d", 260)
    X["breadth_change"] = get("holders", "breadth_change", 65)

    # B7: 1 = dividend month, 0 = another stock with an ex-date in the 12 calendar months up to this month end
    div = pd.read_parquet(k.DATA / "stock_dividend_events.parquet")
    div = div[(div.amount.astype(float) > 0) & div.symbol.isin(P["symbols"])]
    month = lambda d: np.asarray(d, "datetime64[M]").astype(int) - 360                 # months since January 2000
    ex, m = np.zeros((400, len(P["symbols"])), bool), month(div.report_date.to_numpy("datetime64[D]"))
    ex[m[m >= 0], pd.Index(P["symbols"]).get_indexer(div.symbol)[m >= 0]] = True
    paid = np.array([ex[i - 11:i + 1].any(0) for i in month(P["dates"][M])])
    due = get("prices", "div_month", 0)
    X["B7"] = np.where(due == 1, 1.0, np.where((due == 0) & paid, 0.0, np.nan))

    # B8: the 500 most traded, momentum per unit of risk
    dollars = np.nan_to_num(P["C"].astype(float) * P["V"])
    X["size"] = np.array([dollars[max(s - 251, 0):s + 1].sum(0) for s in M])
    X["B8"] = np.full(X["size"].shape, np.nan)
    for j, s in enumerate(M):
        big = np.argsort(-np.where(P["ok"][s + 1], X["size"][j], -1), kind="stable")[:500]
        r = P["R"][max(s - 251, 1):s + 1][:, big]
        X["B8"][j, big] = np.where(np.isfinite(r).sum(0) >= 200, X["mom_12_1"][j, big] / np.nanstd(r, axis=0, ddof=1), np.nan)
    X["size"] = np.where(X["size"] > 0, X["size"], np.nan)
    return X


def sides(P, X, when, groups=False):
    """book.level_book one side at a time: {1: (return, cost) of owning the top, -1: of owning the bottom}, and how many stocks."""
    T, N = P["OO"].shape
    out, names = {}, []
    for side in (1, -1):
        r, cost, held = np.full(T, np.nan), np.zeros(T), np.zeros(N)
        for j, s in enumerate(when):
            a, z = s + 1, (when[j + 1] + 1 if j + 1 < len(when) else min(s + 1 + int(np.median(np.diff(when))), T - 1))
            x = np.where(P["ok"][a], X[j], np.nan)
            good = np.where(np.isfinite(x))[0]
            order = good[np.lexsort((P["jitter"][good], x[good]))]
            m = int(len(good) * 0.2)
            pick = order[x[order] == (side == 1)] if groups else order[-m:] if side == 1 else order[:m]
            w = np.zeros(N)
            if m >= 20 and len(pick) >= 20:
                w[pick] = 1 / len(pick)
                names.append(len(pick))
            cost[a] = B.COST * np.abs(w - held).sum()
            for t in range(a, z if w.any() else a):
                R = np.nan_to_num(P["OO"][t])
                r[t] = w @ R
                w = w * (1 + R)
            held = w
        out[side] = B.monthly(P, r), B.monthly(P, np.where(np.isfinite(r), cost, np.nan))
    return out, int(np.median(names))


def verdict(d, sign, claim):
    """PASS, LEAD or FAIL by the letter. Claims of Part E cannot pass: 'forward' beyond 3.3 with the same sign later, else 'info'."""
    t, same = sign * d["primary"]["t"], sign * d["confirm"]["pct"] > 0
    if claim:
        return "forward" if t > 3.3 and same else "info"
    paid = d["primary"]["net_pct"] > 0 and d["confirm"]["net_pct"] > 0
    hard = t >= 3.3 and all(sign * d[h] >= 2 for h in ("t_without_best_year", "t_one_later", "t_after_size_momentum_volatility"))
    return "PASS" if hard and same and paid else "LEAD" if t >= 2 and same and paid else "FAIL"


def numbers(P, r, c, span, sign, factors=None):
    a = B.alpha(P, r, c, span, factors)
    return {"pct": round(a["pct"], 3), "t": round(a["t"], 2), "net_pct": round(sign * a["pct"] - a["cost_pct"], 3), "periods": a["months"], "from": span[0]}


def test(P, M, X, name, sign, books):
    groups = name == "B7"
    def book(x):
        if not groups:
            return B.level_book(P, x, M)
        g = sides(P, x, M, True)[0]
        return g[1][0] - g[-1][0], g[1][1] + g[-1][1]
    n = (np.isfinite(X) & P["ok"][M + 1]).sum(1)
    span = (str(max(P["month"][M[np.argmax(n >= 300)] + 1], np.datetime64("2006-01"))), END)
    r, c = book(X)
    own, held = sides(P, X, M, groups)
    d = {"expected": "+" if sign > 0 else "-", "primary": numbers(P, r, c, span, sign), "confirm": numbers(P, r, c, CONFIRM, sign),
         "long_only_primary": numbers(P, *own[sign], span, 1), "long_only_confirm": numbers(P, *own[sign], CONFIRM, 1), "trades_or_names": held}
    if sign * d["primary"]["t"] >= 1.8:
        p = r[(r.index >= np.datetime64(span[0])) & (r.index <= np.datetime64(span[1]))]
        rest = p - B.alpha(P, r, c, span)["beta"] * B.monthly(P, P["all"]).reindex(p.index)
        best = (sign * rest).groupby(p.index.year).sum().idxmax()
        late = np.vstack([np.full((1, X.shape[1]), np.nan), X[:-1]])
        d["best_year"], d["t_without_best_year"] = int(best), numbers(P, p[p.index.year != best], c, span, sign)["t"]
        d["t_one_later"] = numbers(P, *book(late), span, sign)["t"]
        d["t_after_size_momentum_volatility"] = numbers(P, r, c, span, sign, {b: v for b, v in books.items() if b != name})["t"]
    return d


def main(out="batch6_levels.json"):
    warnings.filterwarnings("ignore")
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))                 # ties are broken at random, once
    M = B.last_sessions(P)
    X = signals(P, M)
    books = {c: B.level_book(P, X[c], M)[0] for c in BOOKS}
    res = {}
    for name, sign in {**EXPECTED, "size": 1, "mom_12_1": 1}.items():
        d = test(P, M, X[name], name, sign, books)
        control = name in ("size", "mom_12_1")
        d["verdict"] = "control book" if control else verdict(d, sign, name[0] != "B")
        d["choices"] = CHOICES["all"] + CHOICES.get(name, []) + (["No sign is registered; high minus low is shown."] if control else [])
        res[BOOKS[name] if control else name] = d
        p, q, lo = d["primary"], d["confirm"], d["long_only_primary"]
        print(f"{name:22s}{d['expected']} {p['from']} {p['periods']:3d} {p['pct']:+.3f} t {p['t']:+.2f} net {p['net_pct']:+.3f} | {q['pct']:+.3f} t {q['t']:+.2f} net {q['net_pct']:+.3f}"
              f" | long {lo['pct']:+.3f} t {lo['t']:+.2f} | {d['verdict']}", {h: v for h, v in d.items() if h.startswith("t_")}, flush=True)
    res["volatility"] = {**res["idio_vol_60d"], "verdict": "control book"}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
