"""Batch 6, final numbers for the event signals: Part C, its placebo, the event claims of Part E and the two SPY claims.

Rules: PROTOCOL-batch6.md. Prices, universe and returns come from signals/book.py. The event book is written out here,
because book.event_book differs from the page in two ways: it drops every month with fewer than 10 days in the market
(the page adds up all days on which at least 5 stocks are held), and it charges one purchase and one sale per event
(the page charges every purchase and sale, and equal amounts each day means trading each day).

Run: SIGNAL_OUT_DIR=<panel> SIGNAL_DATA_DIR=<raw tables> SIGNAL_FEATURES=<signal tables> python batch6_events.py [out.json]
Takes about half a minute and 2 GB.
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
PRIMARY, CONFIRM = ("2006-01", "2022-12"), ("2023-01", "2026-11")
CHOICES = {
    "all": ["A stock is held only while it is in the universe (member, open of at least $5 as traded), as in book.py.",
            "Every month with at least one day in the market counts. The universe's return is that of the whole month.",
            "pct and t are the book itself; net_pct is what a trader earns who goes the EXPECTED way, after the cost of every trade.",
            "Rare events never reach 300 stocks a month, so PRIMARY starts with the first month in which the book exists."],
    "minus": ["Nothing to buy when the expected sign is minus, so there is no long side."],
    "C1": ["book.py unchanged gives t -2.31 on the 71 of 142 months with 10 days or more, and no CONFIRM number at all (15 months, it asks for 24)."],
    "C2": ["One signed book: bought and shorted stocks in equal amounts, each against the average stock.",
           "The three reports share calendar month, weekday and week of the month. This year's day is the same one; a holiday moves it to the next session.",
           "Companies that have already reported are kept, because the page does not exclude them."],
    "C3": ["From January 2009: before that the table has only late reports (phase1.json)."],
    "C3_placebo": ["The C3 events moved 126 sessions later. Should show nothing."],
    "C4": ["A quarter of the rows of expected_report in each calendar quarter, by expected date; equal dates at random, once."],
    "analyst_sue": ["At or above 80% of the values of the 91 days before. The table runs from 2017 to mid-2024."],
    "cong_buy_usd": ["From the first month with a book (January 2014). From May 2015, the first month with 300 stocks, t is 1.61."],
    "SPY": ["Percent per DAY, from the open of the day to the next open, minus the average of all other days; ordinary two-group t.",
            "From close to close the Fed day has t 0.50: the gain sits in the night before the decision.",
            "The three control books are books of stocks held for months, so that last hurdle is left empty here."]}


# ---- the event rows: n = stock, s = last session before the purchase, side = +1 bought, -1 sold short ----

def flag(table, col, above=None):
    d = pd.read_parquet(F / f"{table}.parquet", columns=["n", "s", col]).dropna()
    return (d if above is None else d[d[col] > above])[["n", "s"]].assign(side=1)


def rotation(P):
    """C2: three years in a row on, say, the third Thursday of April. This year's third Thursday may fall earlier or later in the month."""
    e = pd.read_parquet(F / "earnings_times.parquet", columns=["n", "accepted_et", "period_end"]).sort_values("accepted_et")
    e["d"] = e.accepted_et.dt.normalize()
    rows = []
    for n, g in e.drop_duplicates(["n", "period_end"]).groupby("n"):
        end, day = g.period_end.to_numpy("datetime64[D]").astype(int), list(g.d)
        for i in range(len(g)):
            hits = [np.where(np.abs(end - (end[i] - back)) <= 20)[0] for back in (0, 365, 730)]
            if not all(len(h) for h in hits):
                continue
            three = [day[i], day[hits[1][0]], day[hits[2][0]]]
            if len({(x.month, x.weekday(), (x.day - 1) // 7) for x in three}) > 1 or [three[0].year - x.year for x in three] != [0, 1, 2]:
                continue
            first = pd.Timestamp(three[0].year + 1, three[0].month, 1)
            due = first + pd.Timedelta(days=(three[0].weekday() - first.weekday()) % 7 + 7 * ((three[0].day - 1) // 7))
            if due.month == first.month:                                    # else there is no fifth such weekday this year
                rows.append((n, due, due.day - np.mean([x.day for x in three])))
    r = pd.DataFrame(rows, columns=["n", "due", "shift"])
    r = r[(r["shift"].abs() >= 2) & (r.due.to_numpy("datetime64[D]") <= P["dates"][-1])]
    return pd.DataFrame({"n": r.n, "s": np.searchsorted(P["dates"], r.due.to_numpy("datetime64[D]")) - 3, "side": np.where(r["shift"] < 0, 1, -1)})


def first_reporters(P):
    """C4: the first quarter of all reports expected in a calendar quarter."""
    e = pd.read_parquet(F / "expected_report.parquet", columns=["n", "expected_s", "expected_date"])
    e = e.assign(j=P["jitter"][e.n], q=e.expected_date.dt.to_period("Q")).sort_values(["expected_date", "j"])
    e = e[e.groupby("q").cumcount() < (e.groupby("q").n.transform("size") * 0.25).astype(int)]
    return pd.DataFrame({"n": e.n, "s": e.expected_s - 5, "side": 1})


def top_surprises(P):
    a = pd.read_parquet(F / "analyst_surprise.parquet", columns=["n", "s", "analyst_sue"]).dropna().reset_index(drop=True)
    a["d"] = pd.to_datetime(P["dates"][a.s])
    return a[k.prior_rank(a, "analyst_sue", days=91) >= 0.3][["n", "s"]].assign(side=1)


def all_events(P):
    """{test: (rows, K, expected sign)}"""
    c3 = flag("insider", "opportunistic_buy_usd")
    c3 = c3[P["dates"][c3.s] >= np.datetime64("2009-01-01")]
    return {"C1": (flag("eightk", "overdue"), 10, -1), "C2": (rotation(P), 5, 1), "C3": (c3, 60, 1), "C3_placebo": (c3.assign(s=c3.s + 126), 60, 1),
            "C4": (first_reporters(P), 6, 1), "cluster": (flag("insider", "cluster"), 60, 1), "ceo_cfo_buy_usd": (flag("insider", "ceo_cfo_buy_usd"), 60, 1),
            "cong_buy_usd": (flag("congress", "cong_buy_usd", 0), 60, 1), "exec_leaves": (flag("eightk", "exec_leaves"), 60, -1),
            "buyback_announced": (flag("eightk", "buyback_announced"), 60, 1), "impairment": (flag("eightk", "impairment"), 60, -1),
            "analyst_sue": (top_surprises(P), 60, 1)}


# ---- the book ----

def event_book(P, rows, K, least=5):
    """Equal amounts each day in every stock with an event in the last K sessions, against the average stock. One row per month."""
    T, N = P["OO"].shape
    on = np.zeros((T + K + 200, N), np.int8)
    for s, n, side in sorted(zip(rows.s, rows.n, rows.side)):
        on[s + 1:s + 1 + K, n] = side                                       # a newer event replaces an older one
    on = np.where(P["ok"], on[:T], 0)
    count = np.abs(on).sum(1)
    R, held = np.nan_to_num(P["OO"]), count >= least
    W = on / np.maximum(count, 1)[:, None] * held[:, None]                  # the money in each stock, reset every day
    daily = (W * (R - np.nan_to_num(P["all"])[:, None])).sum(1)
    trades = np.r_[0, np.abs(W[1:] - W[:-1] * (1 + R[:-1])).sum(1)]         # bought or sold at each open to get there
    m = pd.DataFrame({"r": daily, "cost": B.COST * trades, "days": held, "all": P["all"], "names": np.where(held, count, np.nan)}).groupby(P["month"])
    m = m.agg({"r": "sum", "cost": "sum", "days": "sum", "all": "sum", "names": "mean"})
    return m[m.days > 0]


def line(m, span, factors=None):
    """Intercept, its ordinary t, the average cost, and the part of each month that the universe does not explain."""
    m = m[(m.index >= np.datetime64(span[0])) & (m.index <= np.datetime64(span[1]))]
    X = np.column_stack([np.ones(len(m)), m["all"], *[f.reindex(m.index).fillna(0) for f in factors or []]])
    b = np.linalg.lstsq(X, m.r.to_numpy(), rcond=None)[0]
    e = m.r.to_numpy() - X @ b
    return b[0], b[0] / np.sqrt(e @ e / (len(m) - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0]), m.cost.mean(), pd.Series(b[0] + e, m.index), m


def numbers(m, span, sign):
    a, t, cost, _, m = line(m, span)
    return {"pct": round(100 * a, 3), "t": round(t, 2), "net_pct": round(100 * (sign * a - cost), 3), "periods": len(m), "from": str(m.index[0])[:7]}


def verdict(d, sign, claim):
    """PASS, LEAD or FAIL by the letter. Claims of Part E cannot pass: 'forward' beyond 3.3 with the same sign later, else 'info'."""
    t, same = sign * d["primary"]["t"], sign * d["confirm"]["pct"] > 0
    if claim:
        return "forward" if t > 3.3 and same else "info"
    paid = d["primary"]["net_pct"] > 0 and d["confirm"]["net_pct"] > 0
    hard = t >= 3.3 and all(sign * d[h] >= 2 for h in ("t_without_best_year", "t_one_later", "t_after_size_momentum_volatility"))
    return "PASS" if hard and same and paid else "LEAD" if t >= 2 and same and paid else "FAIL"


def test(P, rows, K, sign, books):
    m = event_book(P, rows, K)
    d = {"expected": "+" if sign > 0 else "-", "primary": numbers(m, PRIMARY, sign), "confirm": numbers(m, CONFIRM, sign)}
    buy = event_book(P, rows[rows.side > 0], K) if (rows.side < 0).any() else m
    d["long_only_primary"], d["long_only_confirm"] = (numbers(buy, s, 1) if sign > 0 else None for s in (PRIMARY, CONFIRM))
    _, _, _, rest, p = line(m, PRIMARY)
    d["trades_or_names"] = round(float(p.names.median()), 1)
    if sign * d["primary"]["t"] >= 1.8:
        best = (sign * rest).groupby(rest.index.year).sum().idxmax()
        d["best_year"], d["t_without_best_year"] = int(best), round(line(p[p.index.year != best], PRIMARY)[1], 2)
        d["t_one_later"] = round(line(event_book(P, rows.assign(s=rows.s + 1), K), PRIMARY)[1], 2)
        d["t_after_size_momentum_volatility"] = round(line(m, PRIMARY, books)[1], 2)
    return d


def control_books(P):
    """Level books on dollar volume over 252 sessions, mom_12_1 and idio_vol_60d."""
    M, px = B.last_sessions(P), pd.read_parquet(F / "prices.parquet", columns=["n", "s", "mom_12_1", "idio_vol_60d"])
    dollars = np.nan_to_num(P["C"].astype(float) * P["V"])
    size = np.array([dollars[max(s - 251, 0):s + 1].sum(0) for s in M])
    X = [np.where(size > 0, size, np.nan)] + [B.as_known(P, px[px.s.isin(M)], c, M, 0) for c in ("mom_12_1", "idio_vol_60d")]
    return [B.level_book(P, x, M)[0] for x in X]


def spy_days(P, on, held):
    """SPY on the chosen sessions minus SPY on all others. held = sessions per round trip, to spread its cost."""
    def gap(R, on, span, skip=None):
        y = P["month"].astype("datetime64[Y]").astype(int) + 1970
        use = (P["month"] >= np.datetime64(span[0])) & (P["month"] <= np.datetime64(span[1])) & np.isfinite(R) & (y != skip)
        a, b = R[use & on], R[use & ~on]
        v = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
        by = pd.Series(a - b.mean()).groupby(y[use & on]).sum()
        return a.mean() - b.mean(), (a.mean() - b.mean()) / np.sqrt(v * (1 / len(a) + 1 / len(b))), len(a), int(by.idxmax())
    R, d = P["OO"][:, P["spy"]], {"expected": "+", "unit": "% per day"}
    for name, span in (("primary", PRIMARY), ("confirm", CONFIRM)):
        g, t, n, best = gap(R, on, span)
        d[name] = d[f"long_only_{name}"] = {"pct": round(100 * g, 3), "t": round(t, 2), "net_pct": round(100 * (g - 2 * B.COST / held), 3), "periods": n, "from": span[0]}
        d[f"t_close_to_close_{name}"] = round(gap(P["R"][:, P["spy"]], on, span)[1], 2)
        if name == "primary" and t >= 1.8:
            d["best_year"], d["t_without_best_year"] = best, round(gap(R, on, span, best)[1], 2)
            d["t_one_later"] = round(gap(R, np.r_[False, on[:-1]], span)[1], 2)
            d["t_after_size_momentum_volatility"] = None                    # one ETF on single days: books of stocks do not apply
    d["trades_or_names"] = 1
    return d


def main(out="batch6_events.json"):
    warnings.filterwarnings("ignore")
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))
    books, res = control_books(P), {}
    for name, (rows, K, sign) in all_events(P).items():
        d = res[name] = test(P, rows[rows.s + 1 < len(P["dates"])], K, sign, books)
        d["verdict"] = "placebo" if "placebo" in name else verdict(d, sign, name[0] != "C")
        d["choices"] = CHOICES["all"] + CHOICES.get(name, []) + (CHOICES["minus"] if sign < 0 else [])
    day = pd.read_parquet(F / "market_days.parquet").sort_values("s")
    for name, on, held in (("spy_day_before_fed", day.fed_sessions == 1, 1), ("spy_turn_of_month", (day.month_left == 0) | (day.month_day <= 3), 4)):
        d = res[name] = spy_days(P, on.to_numpy(), held)
        d["verdict"], d["choices"] = verdict(d, 1, True), CHOICES["SPY"]
    for name, d in res.items():
        p, q = d["primary"], d["confirm"]
        print(f"{name:20s}{d['expected']} {p['from']} {p['periods']:3d} {p['pct']:+.3f} t {p['t']:+.2f} net {p['net_pct']:+.3f} | {q['periods']:3d} {q['pct']:+.3f} t {q['t']:+.2f} net {q['net_pct']:+.3f} | {d['verdict']}",
              {h: v for h, v in d.items() if h.startswith("t_") or h == "best_year"}, d["trades_or_names"])
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
