"""Batch 10, step 1: the list of stocks and weeks. Rules are fixed in PROTOCOL-batch10.md.

Runs on your own computer, because it needs the big price panel. The list holds no Alpaca data and no dollar
prices. Step 2, research/cheap_options.py in the repo ai-trading-bot, adds the option prices.

One row = one stock in one week:
  signal, entry, exit           S, E and X. Also the session before S, and entry and exit one session later
  expiry, rate                  the monthly expiry, and the 3-month Treasury yield of S (0.05 = 5%)
  rv, rv_before                 realised volatility up to S, and up to the session before S
  day_move                      the stock's close / open - 1 on S, to notice when Alpaca means another company
  splits, exdivs                dates after S and up to the later exit. Step 2 decides which of them count
  bot72                         1 for the bot's own stocks

A stock whose next earnings report is expected from S to five days after the expiry is not in the list.
How the expected date is found (the same way as features/build_prices.py, build_expected):
  The next report is the one for the quarter after the last quarter reported. It is expected 52 weeks after last
  year's report for that quarter. expected_report.parquet holds the same dates, but as rows that begin 10 sessions
  before the date, and without a row when the report came earlier than that. Here we look up to 58 days ahead, so
  the absence of a row would tell us the future. That is why the dates are worked out again, from the same reports.
  - A report counts as out when it was public by 9:00 on S. One that comes after the close of S is still ahead:
    the option prices of S have its jump in them.
  - A report that is late is still ahead, so the stock stays out until it comes.
  - No report a year ago for the next quarter (new companies, gaps in the data, Berkshire) means that nobody can
    say when it comes. Those stocks are left out too.

Run: SIGNAL_WORK=<working folder of batch 6> SIGNAL_OUT_DIR=<panel dir> SIGNAL_DATA_DIR=<raw data dir> \
     python batch10_weeks.py cheap_options_weeks.csv.gz
Set EVALS_RESEARCH=<evals repo>/research if this file is not in that folder. One minute, 2 GB.
"""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RESEARCH = Path(os.environ.get("EVALS_RESEARCH", Path(__file__).resolve().parent))
sys.path[:0] = [str(RESEARCH), str(RESEARCH / "signals"), str(RESEARCH / "features")]
import core as k  # noqa: E402
from batch5_trades import expiry  # noqa: E402
from build_prices import HOL, read_events  # noqa: E402
from panel import BOT72  # noqa: E402

FIRST, LAST = np.datetime64("2024-02-21"), np.datetime64("2026-11-18")      # entry sessions
TOP, WINDOW, LEAST, AFTER = 300, 252, 150, 5
DAY = np.timedelta64(1, "D")


def top_stocks(P, year, y):
    """The stocks of year y: the most traded ones of the year before, among batch 6's universe."""
    last = year == y - 1
    dollars = pd.DataFrame(P["C"][last].astype(float) * P["V"][last]).median().to_numpy()
    dollars = np.where(P["member"][year == y].any(0), np.nan_to_num(dollars), -1)
    top = np.argsort(-dollars, kind="stable")[:TOP]
    assert dollars[top].min() > 0
    return top


def reports(D):
    """Every report once, the exact time when there is one: {column: table sorted by fiscal quarter}."""
    ev, out = read_events(D), {}
    near = lambda u, v: np.abs((u - v).astype(int)) <= 20
    for n, g in ev.sort_values(["q", "d"]).groupby("n"):                # the first one, if a quarter has two
        q, exact = g.q.to_numpy("datetime64[D]"), g.exact.to_numpy()
        use = [exact[i] or not near(q[exact], q[i]).any() for i in range(len(g))]
        g = g[use].drop_duplicates("q")
        due = np.busday_offset(g.d.to_numpy("datetime64[D]") + 364 * DAY, 0, roll="forward", holidays=HOL)
        out[n] = pd.DataFrame({"q": g.q.to_numpy("datetime64[D]"), "known": g.known.to_numpy(), "due": due})
    return out


def next_report(g, s):
    """The day on which the next report is expected, as known before the prices of session s. None if unknown."""
    if g is None or not (g.known < s).any():
        return None
    last = g.q[g.known < s].max()                                       # the last quarter reported
    ahead = (g.q - last).dt.days + 365                                  # from there to the same quarter a year later
    nxt = g[(ahead > 20) & (ahead <= 130)]                              # the next quarter. Kroger's can be 123 days away
    return nxt.due.iloc[0] if len(nxt) else None


def realised(P, ev):
    """Yearly volatility of daily log returns over 252 sessions, without reports and the session after each."""
    R = np.full(P["TRC"].shape, np.nan)
    with np.errstate(invalid="ignore"):
        R[1:] = np.log(P["TRC"][1:] / P["TRC"][:-1])
    for more in (0, 1):
        R[np.minimum(ev.t.to_numpy() + more, len(R) - 1), ev.n.to_numpy()] = np.nan
    return lambda s, n: np.nanstd(R[s - WINDOW + 1:s + 1, n], ddof=1) * 252 ** .5 \
        if np.isfinite(R[s - WINDOW + 1:s + 1, n]).sum() >= LEAST else np.nan


def report_sessions(P):
    """Session t of every report. The 8-K's own day when its time is known: the stock jumps then, not on the
    earlier day that some companies write in it. The date of the calendar always counts as well: it fills the gaps,
    and it catches the few 8-K days that are wrong. Where the two differ, both are taken out of the volatility."""
    exact = pd.read_parquet(k.OUT / "events.parquet", columns=["n", "qe", "t"])
    other = read_events(P["dates"])
    other = other[~other.exact].assign(t=lambda x: x.known, qe=lambda x: x.q)[["n", "qe", "t"]]
    return pd.concat([exact, other[other.t < len(P["dates"])]]).astype({"n": int, "t": int})


def days_of(name):
    """{symbol: days} of a table of splits or dividends."""
    t = pd.read_parquet(k.DATA / f"{name}.parquet")
    return {a: np.unique(pd.to_datetime(d).to_numpy("datetime64[D]")) for a, d in t.groupby("symbol").report_date}


def weeks(D):
    """Index of S, E, X for every week, and the expiry."""
    monday = (D.astype(int) + 3) // 7
    late = (D.astype(int) + 3) % 7 >= 2                                 # Wednesday or later
    e = np.array([i for i in np.where(late)[0] if i == 0 or not (late[i - 1] and monday[i - 1] == monday[i])])
    x = dict(zip(e, e[1:]))
    e = e[(D[e] >= FIRST) & (D[e] <= LAST)]
    return [(i - 1, i, x[i], str(day)) for i, day in zip(e, expiry(D[e], D))]


def main(out):
    P, _ = k.load()
    D, sy = P["dates"].astype("datetime64[D]"), P["symbols"]
    year = D.astype("datetime64[Y]").astype(int) + 1970
    rep, rv = reports(D), realised(P, report_sessions(P))
    split, exdiv = days_of("stock_split_events"), days_of("stock_dividend_events")
    bill = pd.read_parquet(k.DATA / "daily_treasury_yield.parquet").dropna(subset=["bc_3month"])
    bill = pd.Series(bill.bc_3month.to_numpy(float), pd.to_datetime(bill.report_date)).sort_index()
    top = {y: top_stocks(P, year, y) for y in np.unique(year[(D >= FIRST) & (D <= LAST)])}
    rows, why, lines = [], Counter(), weeks(D)
    for s, e, x, ends in lines:
        days = {"before": D[s - 1], "signal": D[s], "entry": D[e], "exit": D[x], "late_entry": D[e + 1],
                "late_exit": D[x + 1], "expiry": ends, "rate": bill[:D[s]].iloc[-1]}
        inside = lambda found: " ".join(str(d) for d in found if D[s] < d <= D[x + 1])
        for n in (*top[year[e]], P["spy"]):
            a = sy[n]
            if n != P["spy"]:
                due = next_report(rep.get(n), s)
                if due is None or due <= np.datetime64(ends) + AFTER * DAY:
                    why["no expected date" if due is None else "report expected"] += 1
                    continue
            v, before = rv(s, n), rv(s - 1, n)
            if np.isnan(v):
                why["under 150 returns"] += 1
                continue
            rows.append({"symbol": a, "bot72": int(a in BOT72), **days, "rv": v, "rv_before": before,
                         "day_move": P["C"][s, n] / P["O"][s, n] - 1.,
                         "splits": inside(split.get(a, ())), "exdivs": inside(exdiv.get(a, ()))})
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False, float_format="%.6f", compression={"method": "gzip", "mtime": 0} if out.endswith(".gz") else None)
    own = t[t.symbol != "SPY"]
    print(f"{len(t)} rows, {len(own)} without SPY, {len(lines)} weeks, {own.symbol.nunique()} stocks. Left out: {dict(why)}")
    print("stocks a week:", own.groupby("entry").size().describe().round(1).to_dict())
    print("of the bot's:", own[own.bot72 == 1].groupby("entry").size().describe().round(1).to_dict())
    print("with a split:", (own.splits != "").sum(), " with an ex-dividend day:", (own.exdivs != "").sum())
    print("expiries that are not a Friday:", sorted({d for d in t.expiry if pd.Timestamp(d).dayofweek != 4}))


if __name__ == "__main__":
    main(*sys.argv[1:2])
