"""Batch 7, final numbers: the ideas of batch 6 in the US stocks ranked 1,001 to 3,000 by dollar volume.

Rules: PROTOCOL-batch7.md, and PROTOCOL-batch6.md where that page is silent. The engine and every definition are the final
scripts of batch 6, imported. Only four things are new here: the universe, the cost of 0.15% a trade, PRIMARY from 2008,
and the long side measured against SPY. What the referee decided where the page is open is in CHOICES.

Run: SIGNAL_OUT_DIR=<panel> SIGNAL_DATA_DIR=<raw tables, with the clean split list> SIGNAL_FEATURES=<signal tables>
     python batch7.py <path to ai-trading-bot> [out.json]
Takes about two minutes and 3 GB.
"""
import gc
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "signals")]
import book as B  # noqa: E402

B.COST = 0.0015                                             # set before the next line: batch6_models reads it once
import batch6_events as E  # noqa: E402
import batch6_levels as L  # noqa: E402
import batch6_models as A  # noqa: E402
import core as k  # noqa: E402

START, END, CONFIRM = "2008-01", "2022-12", ("2023-01", "2026-11")
# id: (what, expected sign, its name in batch 6)
TESTS = {"R1": ("Average of four account ranks", 1, "B3"), "R2": ("Positive and specific earnings calls", 1, "B5"),
         "R3": ("Momentum divided by volatility", 1, "B8"), "R4": ("Buyback announced, 60 sessions", 1, "buyback_announced"),
         "R5": ("An executive leaves, 60 sessions", -1, "exec_leaves"), "R6": ("Earnings drift: SUE slope, 20 sessions", 1, "A-E01"),
         "R7": ("Ten event features, equal weights, 20 sessions", 1, "A-C1"), "R8": ("More drift on crowded reporting days, 20 sessions", 1, "A-S5"),
         "R9": ("Insider purchases without a yearly pattern, 60 sessions", 1, "C3"), "R10": ("The bot's job with 14 signals, 5 sessions", 1, "D3"),
         "R11": ("The bot's shipped model, 5 sessions", 1, "A-AUDIT"), "B1": ("Companies that issue shares", -1, "B1"),
         "size": ("Dollar volume over 252 sessions, high minus low", 1, "size"), "momentum": ("mom_12_1, high minus low", 1, "momentum"),
         "volatility": ("idio_vol_60d, high minus low", -1, "volatility")}
CHOICES = {
    "all": ["Where the page is open, the reading fixed in batch 6 decides.",
            "$5 test: the split list cleaned by the panel builder (two splits listed twice, splits that never happened). With the raw list no verdict changes.",
            "pct and t are the result itself. net_pct is what someone earns who goes the EXPECTED way, after 0.15% of every purchase and sale. Borrowing fees are not included.",
            "cost_at_zero_pct: the cost of one purchase or sale at which the result is gone.",
            "Best year: the calendar year that adds most in the expected direction. Verdicts use unrounded values.",
            "Long side against SPY, batch 6's two forms with SPY in place of the universe: books = part of the month SPY does not explain; trades = top fifth minus SPY over the same sessions, no beta."],
    "level": ["First month: the month after the first month end with at least 300 tradable stocks that have a value, not before January 2008. The count may fall below 300 again later.",
              "A month with fewer than 20 stocks a side holds nothing and does not count."],
    "R3": ["300 stocks have a value first in January 2007, so it starts in January 2008, a month with 296. Starting in February 2008 gives t 1.20."],
    "R2": ["300 stocks with both ranks that can be bought are first there at the end of April 2012. Earlier starts also fail (batch7_checks.py)."],
    "event": ["Every month with at least one day with 5 stocks counts. Every trade is charged, the daily reset to equal amounts too."],
    "R9": ["Events from January 2009, as in batch 6: before that the table has only late reports."],
    "slope": ["Judged on the slope of the old script: one line per quarter with at least 100 events, returns winsorized at 1% and 99% within the quarter.",
              "Net: the slope minus four trades (0.60%). top_minus_bottom is the same idea in money."],
    "R7": ["The ten features of test_combined.py, unchanged. Two of them differ from a stricter reading (plain volume instead of unexplained volume, the history of universe events only). The strict reading gives t 1.45 and also fails."],
    "R8": ["Crowd = all rows of events.parquet on that session. All of them are universe stocks here. Counting every US company gives t 0.77.",
           "The slope of a product of two ranks is not a return, so net is only a rough guide."],
    "R10": ["Penalty: the rank correlation of each of the last 24 training months, averaged. Result on plain returns, quarters from 2010."],
    "R11": ["Judged on the real top minus bottom fifth, as the page says, winsorized within the quarter. The slope, which batch 6 printed, is in 'slope'.",
            "SMCI is one of the 72 stocks of the bot and has 56 events here. Without it: batch7_checks.py."]}


def result(pct, t, cost, periods, start, sign):
    """pct and cost in % a period. cost_at_zero_pct: how much one trade may cost."""
    return {"pct": pct, "t": t, "net_pct": sign * pct - cost, "cost_at_zero_pct": 100 * B.COST * sign * pct / cost, "periods": int(periods), "from": str(start)[:7]}


def verdict(sign, d):
    p, c = d["primary"], d["confirm"]
    if sign * p["t"] < 2 or sign * c["pct"] <= 0 or min(p["net_pct"], c["net_pct"]) <= 0:
        return "FAIL"
    return "REPLICATED" if min(sign * p["t"] - 0.8, sign * d["t_without_best_year"], sign * d["t_one_later"]) >= 2 else "LEAD"


def versus_spy(P):
    """The panel with SPY in the place of the average stock."""
    return {**P, "all": P["OO"][:, P["spy"]]}


# ---- level books: R1, R2, R3 and the four for information ----

def level_signals(P, M):
    def get(table, col, age):
        rows = pd.read_parquet(L.F / f"{table}.parquet", columns=["n", "s", col])
        return B.as_known(P, rows[rows.s.isin(M)] if table == "prices" else rows, col, M, age)
    label = pd.read_parquet(k.DATA / "stock_profile.parquet", columns=["symbol", "sector"]).drop_duplicates("symbol").set_index("symbol").sector
    sector = label.replace("", np.nan).reindex(P["symbols"]).to_numpy(object)
    ranks = lambda table, col, age: L.sector_rank(P, M, get(table, col, age), sector)
    X = {"B1": ranks("accounts", "share_growth", 30)}
    four = np.stack([ranks("accounts", "operating_profitability", 30), -X["B1"], -ranks("accounts", "accruals", 30), -ranks("accounts", "asset_growth", 30)])
    known = np.isfinite(four).sum(0)
    X["R1"] = np.where(known >= 3, np.nansum(four, 0) / np.maximum(known, 1), np.nan)
    X["R2"] = (ranks("calls", "tone_mgmt", 100) + ranks("calls", "numbers_share", 100)) / 2
    X["momentum"], X["volatility"] = get("prices", "mom_12_1", 0), get("prices", "idio_vol_60d", 0)
    R, dollars = P["R"], np.nan_to_num(P["C"].astype(float) * P["V"])
    size = np.array([dollars[max(s - 251, 0):s + 1].sum(0) for s in M])
    X["size"] = np.where(size > 0, size, np.nan)
    risk = np.array([np.where(np.isfinite(R[max(s - 251, 1):s + 1]).sum(0) >= 200, np.nanstd(R[max(s - 251, 1):s + 1], axis=0, ddof=1), np.nan) for s in M])
    X["R3"] = np.where(P["ok"][M + 1], X["momentum"] / risk, np.nan)            # only stocks that can be bought that day, as in batch 6
    return X


def level_test(P, M, X, sign, start=None):
    def num(r, c, span, sign=sign, P=P):
        a = B.alpha(P, r, c, span)
        return result(a["pct"], a["t"], a["cost_pct"], a["months"], span[0], sign), a["beta"]
    n = (np.isfinite(X) & P["ok"][M + 1]).sum(1)
    span = (start or str(max(P["month"][M[np.argmax(n >= 300)] + 1], np.datetime64(START))), END)
    r, c = B.level_book(P, X, M)
    (primary, beta), (confirm, _) = num(r, c, span), num(r, c, CONFIRM)
    p = r[(r.index >= np.datetime64(span[0])) & (r.index <= np.datetime64(END))]
    best = (sign * (p - beta * B.monthly(P, P["all"]).reindex(p.index))).groupby(p.index.year).sum().idxmax()
    late = np.vstack([np.full((1, X.shape[1]), np.nan), X[:-1]])
    own, held = L.sides(P, X, M)
    S = versus_spy(P)
    return {"unit": "% a month", "primary": primary, "confirm": confirm, "best_year": int(best), "t_without_best_year": num(p[p.index.year != best], c, span)[0]["t"],
            "t_one_later": num(*B.level_book(P, late, M), span)[0]["t"], "stocks_or_trades": held,
            "long_vs_spy": {"primary": num(*own[sign], span, 1, S)[0], "confirm": num(*own[sign], CONFIRM, 1, S)[0]}}


# ---- event books: R4, R5, R9 ----

def event_rows(P):
    rows = {"R4": E.flag("eightk", "buyback_announced"), "R5": E.flag("eightk", "exec_leaves"), "R9": E.flag("insider", "opportunistic_buy_usd")}
    rows["R9"] = rows["R9"][P["dates"][rows["R9"].s] >= np.datetime64("2009-01-01")]
    return {i: r[r.s + 1 < len(P["dates"])] for i, r in rows.items()}


def event_test(P, rows, sign, K=60, least=5):
    def num(m, span, sign=sign):
        a, t, cost, _, m = E.line(m, span)
        return result(100 * a, t, 100 * cost, len(m), m.index[0], sign)
    m, span = E.event_book(P, rows, K, least), (START, END)
    _, _, _, rest, p = E.line(m, span)
    best = (sign * rest).groupby(rest.index.year).sum().idxmax()
    own = E.event_book(versus_spy(P), rows, K, least)
    return {"unit": "% a month", "primary": num(m, span), "confirm": num(m, CONFIRM), "best_year": int(best), "t_without_best_year": E.line(p[p.index.year != best], span)[1],
            "t_one_later": E.line(E.event_book(P, rows.assign(s=rows.s + 1), K, least), span)[1], "stocks_or_trades": float(p.names.median()),
            "long_vs_spy": {"primary": num(own, span, 1), "confirm": num(own, CONFIRM, 1)} if sign > 0 else None}


# ---- trades after earnings: R6, R7, R8, R10, R11 ----

def trade_test(P, e, H, score, xs=None, primary=k.PRIMARY, judged="slope", winsor=True):
    """e: one row per report. xs: the columns of the quarterly line, the judged one first. Fifths are taken of `score`."""
    t, n, y = e.t.to_numpy(), e.n.to_numpy(), f"y{H}"
    e = e.assign(now=e[y], late=k.fwd(P, t, n, H, entry=3, beta=e.beta.to_numpy()), own=k.fwd(P, t, n, H))      # own: minus SPY, no beta
    spans, legs = {"primary": primary, "confirm": k.CONFIRM}, 100 * A.ROUND_TRIP
    num = lambda x, span, cost=legs: result(100 * x.mean(), k.plain_t(x), cost, len(x), span[0], 1)
    def series(y, span, kind):
        q = k.between(e, span)
        if kind == "slope":
            return k.fama_macbeth(q, y, xs, "q")[xs[0]]
        q = q.dropna(subset=[score, y])
        if winsor:
            g = q.groupby("q")[y]
            q = q.assign(**{y: q[y].clip(g.transform("quantile", 0.01), g.transform("quantile", 0.99))})
        f = A.fifths(q, score, y)
        return f.top - f.bottom
    x = series("now", primary, judged)
    best = x.groupby(x.index.year).sum().idxmax()
    d = {"unit": "% a trade", "sessions": H, **{s: num(series("now", span, judged), span) for s, span in spans.items()}, "best_year": int(best),
         "t_without_best_year": k.plain_t(x[x.index.year != best]), "t_one_later": k.plain_t(series("late", primary, judged))}
    own = {s: A.fifths(k.between(e, span).dropna(subset=[y]), score, "own") for s, span in spans.items()}
    d["stocks_or_trades"] = int(own["primary"].each.median())
    d["long_vs_spy"] = {s: num(own[s].top, span, legs / 2) for s, span in spans.items()}
    if xs:
        other = {"slope": "fifths", "fifths": "slope"}[judged]
        d[{"fifths": "top_minus_bottom", "slope": "slope"}[other]] = {s: num(series("now", span, other), span) for s, span in spans.items()}
    return d


def reports(P, bot):
    """{test: the event table and how it is measured}, one at a time because each needs memory."""
    import model_audit
    import test_combined
    import test_community
    import test_pead
    shuffled = lambda e: e.assign(jitter=np.random.default_rng(0).random(len(e)))
    ev = pd.read_parquet(k.OUT / "events.parquet")
    yield "R6", shuffled(test_pead.frame(P, ev)), dict(H=20, score="sue_r", xs=["sue_r"])
    base = shuffled(k.event_frame(P, ev))
    e = base[(base.t >= 280) & (base.t + 2 < len(P["dates"]))].reset_index(drop=True)
    e, signs = test_combined.add_features(P, e, k.sector_ex_self(P, ev)), test_combined.SIGNS
    e["average"] = sum(s * (e.sue_sec if c == "sue_sec" else pd.Series(k.prior_rank(e, c), e.index)).fillna(0) for c, s in signs.items()) / len(signs)
    yield "R7", e.assign(x=k.xrank(e, "average", "q")), dict(H=20, score="average", xs=["x"])
    e = base.copy()
    test_community.s5_crowded_day(P, ev, e)
    yield "R8", e, dict(H=20, score="sue_x_n", xs=["sue_x_n", "sue_r", "n_r"])
    e = A.event_inputs(P)
    yield "R10", e.assign(score=A.predict_events(e)), dict(H=5, score="score", primary=("2010-01-01", k.PRIMARY[1]), judged="fifths", winsor=False)
    e = model_audit.add_model_score(P, base, json.loads((Path(bot) / "data/model.json").read_text())).dropna(subset=["p_up", "y5"])
    yield "R11", e.assign(r=k.xrank(e, "p_up", "q")), dict(H=5, score="p_up", xs=["r"], judged="fifths")


# ---- all of it ----

def rounded(x):
    if isinstance(x, dict):
        return {a: rounded(b) if a != "t" else round(float(b), 2) for a, b in x.items()}
    return round(float(x), 3) if isinstance(x, (float, np.floating)) else x


def in_batch_6(name, i):
    """The same test in the 1,000 largest, at 0.05% a trade. R11: the real fifths, which batch 6 also measured."""
    d = json.loads((HERE / "results" / "batch6.json").read_text())[name]
    part = {s: d[f"real_fifths_{s}"] if i == "R11" else d[s] for s in ("primary", "confirm")}
    return {"id": name, **{s: {c: part[s][c] for c in ("pct", "t", "net_pct", "periods", "from")} for s in part}, "verdict": d["verdict"]}


def main(bot, out="batch7.json"):
    warnings.filterwarnings("ignore")
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))             # ties are broken at random, once
    M = B.last_sessions(P)
    res, X = {}, level_signals(P, M)
    for i, x in X.items():
        res[i] = level_test(P, M, x, TESTS[i][1])
    for i, rows in event_rows(P).items():
        res[i] = event_test(P, rows, TESTS[i][1])
    del X
    for i, e, how in reports(P, bot):
        res[i] = trade_test(P, e, **how)
        gc.collect()
    table = {}
    for i, (what, sign, old) in TESTS.items():
        d = res[i]
        kind = "level" if i in ("R1", "R2", "R3") or i[0] != "R" else "event" if i in ("R4", "R5", "R9") else "slope" if i in ("R6", "R7", "R8") else None
        table[i] = {"what": what, "expected": "+" if sign > 0 else "-", "verdict": verdict(sign, d) if i[0] == "R" else "INFO", **rounded(d),
                    "t_without_best_year": round(float(d["t_without_best_year"]), 2), "t_one_later": round(float(d["t_one_later"]), 2),
                    "choices": CHOICES.get(kind, []) + CHOICES.get(i, []), "batch6": in_batch_6(old, i)}
        r, b = table[i], table[i]["batch6"]
        p, c, lo = r["primary"], r["confirm"], r["long_vs_spy"]
        print(f"{i:10s}{r['expected']} {p['from']} {p['periods']:3d} {p['pct']:+.3f} t {p['t']:+.2f} net {p['net_pct']:+.3f} | {c['pct']:+.3f} t {c['t']:+.2f} net {c['net_pct']:+.3f} | without {r['best_year']} {r['t_without_best_year']:+.2f}"
              f" later {r['t_one_later']:+.2f} | zero at {p['cost_at_zero_pct']:+.2f} | {r['verdict']:10s} | batch 6: {b['primary']['pct']:+.3f} t {b['primary']['t']:+.2f}, {b['confirm']['pct']:+.3f} t {b['confirm']['t']:+.2f} {b['verdict']}"
              + (f" | long-SPY {lo['primary']['pct']:+.2f} t {lo['primary']['t']:+.2f} net {lo['primary']['net_pct']:+.2f}, {lo['confirm']['pct']:+.2f} t {lo['confirm']['t']:+.2f} net {lo['confirm']['net_pct']:+.2f}" if lo else ""), flush=True)
    settings = {"universe": "US stocks ranked 1,001 to 3,000 by median daily dollar volume of the year before, at least $1 million a day, at least $5 as traded",
                "primary": [START, END], "confirm": list(CONFIRM), "cost_per_trade_pct": 100 * B.COST, "tradable_stocks_a_day": {str(y): int(P["ok"][P["dates"].astype("datetime64[Y]") == np.datetime64(str(y))].sum(1).mean()) for y in range(2008, 2027)},
                "hurdles": {"REPLICATED": "t 2.8 and every other condition of the page", "LEAD": "t 2.0, same sign later, above zero after costs in both"}, "choices": CHOICES["all"]}
    Path(out).write_text(json.dumps({"settings": settings, "tests": table}, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
