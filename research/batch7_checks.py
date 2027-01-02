"""Batch 7, the referee's checks: attacks on R4, the one test that replicates, and second readings of R2, R8 and R11.

All of it was chosen after the results were known. It can weaken a result, it cannot create one.

Run: with the three variables of batch7.py, and SIGNAL_WORK=<folder that holds b6/data, the raw 8-K tables>
     python batch7_checks.py <path to ai-trading-bot> [out.json]      (about two minutes, 3 GB)
"""
import json
import os
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch7 as S  # noqa: E402

B, E, k = S.B, S.E, S.k
PRIMARY = (S.START, S.END)
RAW = Path(os.environ.get("SIGNAL_WORK", ".")) / "b6/data/eightk/data"


def both(m):
    """[% a month to 2022, t, after costs; the same from 2023]"""
    out = []
    for span in (PRIMARY, S.CONFIRM):
        a, t, cost = E.line(m, span)[:3]
        out += [round(float(100 * a), 3), round(float(t), 2), round(float(100 * (a - cost)), 3)]
    return out


def robust_t(y, x, w=None, lags=3):
    """t of the intercept with errors that may differ in size and hang together for three months. w: weights of the months."""
    w = np.ones(len(y)) if w is None else w / w.mean()
    X = np.column_stack([np.ones(len(y)), x])
    inv = np.linalg.inv(X.T @ (w[:, None] * X))
    b = inv @ X.T @ (w * y)
    u = X * (w * (y - X @ b))[:, None]
    V = u.T @ u
    for i in range(1, lags + 1):
        g = u[i:].T @ u[:-i]
        V += (1 - i / (lags + 1)) * (g + g.T)
    return b[0] / np.sqrt((inv @ V @ inv)[0, 0]), 100 * b[0]


def buybacks(P):
    rows, out = S.event_rows(P)["R4"], {}
    s, n, T = rows.s.to_numpy(), rows.n.to_numpy(), len(P["dates"])
    say = lambda name, v: (out.__setitem__(name, v), print(f"{name:66s}", v, flush=True))
    main = E.event_book(P, rows, 60)
    say("registered", both(main))

    # how the t is computed
    p = main[(main.index >= np.datetime64(PRIMARY[0])) & (main.index <= np.datetime64(PRIMARY[1]))]
    say("t with robust errors, 3 months", [round(float(v), 2) for v in robust_t(p.r.to_numpy(), p["all"].to_numpy())])
    say("the same, months weighted by the number of stocks [t, %]", [round(float(v), 2) for v in robust_t(p.r.to_numpy(), p["all"].to_numpy(), p.names.to_numpy())])
    rest = E.line(main, PRIMARY)[3]
    say("sum per year to 2022, %", {int(y): round(100 * float(v), 1) for y, v in rest.groupby(rest.index.year).sum().items()})
    say("stocks held a day", {int(y): round(float(v), 1) for y, v in main.names.groupby(main.index.year).mean().items()})
    for least in (10, 20, 30):
        say(f"only days with at least {least} stocks", both(E.event_book(P, rows, 60, least)))

    # what a buyer really pays: the first session from another price
    OO, O, H, Lo, C = P["OO"], *(P[c].astype(float) for c in "OHLC")
    first = (s + 1, n)
    for name, paid in (("bought at the middle of the first day's range", (H + Lo) / 2), ("bought at the first day's close", C), ("bought at the worst price of the first day, for scale", H)):
        new = OO.copy()
        new[first] = (1 + OO[first]) * O[first] / paid[first] - 1
        new[first] = np.where(np.isfinite(new[first]), new[first], OO[first])
        say(name, both(E.event_book({**P, "OO": new}, rows, 60)))
    for lag in (1, 5, 20):
        say(f"bought {lag} sessions later", both(E.event_book(P, rows.assign(s=s + lag), 60)))
    for cost in (0.003, 0.005):
        m = main.assign(cost=main.cost * cost / B.COST)
        say(f"a trade costs {100 * cost:.1f}%", both(m))

    # is it the news, or only better companies?
    on = np.zeros((T + 400, len(P["symbols"])), bool)                              # a buyback in the last 60 sessions
    for a, b in zip(s, n):
        on[a + 1:a + 61, b] = True
    quiet = {**P, "ok": P["ok"] & ~on[:T]}                                         # the average stock itself stays the same
    for lag in (60, 126, 189, 252):
        say(f"the same events {lag} sessions later", both(E.event_book(P, rows.assign(s=s + lag), 60)))
        say(f"{lag} sessions later, without stocks that announced again", both(E.event_book(quiet, rows.assign(s=s + lag), 60)))
    say("the same events 126 sessions earlier", both(E.event_book(P, rows[s > 200].assign(s=s[s > 200] - 126), 60)))
    always = P["ok"] & np.isin(np.arange(len(P["symbols"])), n)                    # looks ahead on purpose: who ever announces one
    def hold(which):
        c, R = which.sum(1), np.nan_to_num(OO)
        r = np.where(c >= 5, np.where(which, R, 0).sum(1) / np.maximum(c, 1) - np.nan_to_num(P["all"]), 0)
        m = pd.DataFrame({"r": r, "cost": 0.0, "days": c >= 5, "all": P["all"], "names": c}).groupby(P["month"]).sum()
        return m[m.days > 0]
    say("companies that ever announce one, on all other days, no costs", both(hold(always & ~on[:T])))

    # is it more than the drift after earnings?
    times = set(zip(*pd.read_parquet(E.F / "earnings_times.parquet", columns=["n", "s"]).to_numpy().T))
    near = np.array([any((b, a + d) in times for d in (-1, 0, 1)) for a, b in zip(s, n)])
    say("announced with results", [int(near.sum())] + both(E.event_book(P, rows[near], 60)))
    say("announced without results", [int((~near).sum())] + both(E.event_book(P, rows[~near], 60)))
    say("after size, momentum and volatility", [round(float(v), 3) for span in (PRIMARY, S.CONFIRM) for v in (lambda a: (100 * a[0], a[1]))(E.line(main, span, E.control_books(P)))])
    return out, set(zip(n, s))


def reports(P, bot, flagged):
    out, M = {}, B.last_sessions(P)
    say = lambda name, v: (out.__setitem__(name, v), print(f"{name:66s}", v, flush=True))
    short = lambda d: [round(float(d[s][c]), 2 if c == "t" else 3) for s in ("primary", "confirm") for c in ("pct", "t", "net_pct")]
    X = S.level_signals(P, M)["R2"]
    for start in ("2008-01", "2009-04"):
        say(f"R2 from {start}", short(S.level_test(P, M, X, 1, start)))
    for i, e, how in S.reports(P, bot):
        if i == "R8":                                                              # results of every US company that day, also those without a price today
            f = duckdb.sql(f"""select distinct cik, cast(accepted_at_et as date) d from read_parquet('{RAW}/filings/*.parquet', union_by_name=true)
                where not coalesce(is_amendment, false) and accepted_at_et is not null and accession_no in
                (select accession_no from read_parquet('{RAW}/items/*.parquet', union_by_name=true) where item_code like '%2.02%')""").df()
            f["t"] = np.searchsorted(P["dates"], f.d.to_numpy("datetime64[D]"))
            g = e.assign(n_ann=e.t.map(f.groupby("t").cik.nunique()).astype(float))
            g["n_r"] = k.prior_rank(g, "n_ann")
            say("R8, every US company counted", short(S.trade_test(P, g.assign(sue_x_n=g.sue_r * g.n_r), **how)))
            year, known = pd.to_datetime(f.d).dt.year, set(duckdb.sql(f"""select distinct cast(cik as bigint) c from '{k.DATA / 'stock_sec_filing.parquet'}'
                where symbol in (select distinct symbol from '{k.DATA / 'stock_prices.parquet'}') and cik is not null""").df().c)
            firms = f.assign(y=year, has=f.cik.astype("int64").isin(known)).groupby(["y", "cik"]).has.agg(["first", "size"])
            firms = firms[firms["size"] >= 2]["first"].groupby("y").agg(["size", "mean"])
            say("companies with two or more results filings a year, and the share that has prices here", {int(y): [int(a), round(float(b), 2)] for y, (a, b) in firms.iterrows() if y >= 2008})
            # a buyback in the same filing, next to the surprise and the first reaction
            e["buyback"] = [float((n, s) in flagged) for n, s in zip(e.n, e.s0 - 1)]
            say("reports with a buyback in the same filing", int(e.buyback.sum()))
            for H in (5, 20, 60):
                v = []
                for span in (k.PRIMARY, k.CONFIRM):
                    b = k.fama_macbeth(k.between(e, span), f"y{H}", ["buyback", "sue_r", "ear_r"], "q").buyback
                    v += [round(100 * float(b.mean()), 3), round(float(k.plain_t(b)), 2)]
                say(f"buyback next to surprise and reaction, {H} sessions, % a trade", v)
        if i == "R11":
            e = e[~e.bot72]
            say("R11 without SMCI", short(S.trade_test(P, e.assign(r=k.xrank(e, "p_up", "q")), **how)))
    return out


def main(bot, out="batch7_checks.json"):
    warnings.filterwarnings("ignore")
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))
    r4, flagged = buybacks(P)
    res = {"note": "Chosen after the results were known. Lists: % to 2022, t, % after costs, then the same from 2023, unless the name says otherwise.", "R4": r4, "other": reports(P, bot, flagged)}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
