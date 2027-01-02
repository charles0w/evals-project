"""Batch 6, final numbers for the models: Part D (D1 ridge, D2 trees, D3 the bot's own job) and Part A (the earlier tests on the right dates).

Rules: PROTOCOL-batch6.md. Engine: signals/book.py and signals/core.py. Part A runs the old scripts themselves, from a
temporary copy because they write their results next to themselves, with the ordinary t in place of Newey-West.

Run: SIGNAL_OUT_DIR=<panel> SIGNAL_DATA_DIR=<raw tables> SIGNAL_FEATURES=<signal tables>
     python batch6_models.py <path to ai-trading-bot> [out.json] [D1 D2 D3 A]
Takes about four minutes and 4 GB; the parts can also be run one at a time. Needs scikit-learn and scipy.
"""
import gc
import json
import os
import runpy
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent / "signals"))
import book as B  # noqa: E402
import core as k  # noqa: E402

F = Path(os.environ.get("SIGNAL_FEATURES", "features"))
PENALTIES = (10, 100, 1000, 10000, 100000)
ROUND_TRIP = 4 * B.COST                                     # buy and sell, on both sides
# [table, oldest age in sessions, columns]; price columns count only on the month-end row itself
INPUTS = [["accounts", 30, "share_growth operating_profitability gross_profitability accruals asset_growth earnings_yield cash_flow_yield sales_growth d_margin f_score_partial"],
          ["accounts", 65, "eps_sue rev_sue"],
          ["calls", 100, "tone_mgmt tone_answers d_tone_mgmt d_tone_answers uncertainty similarity numbers_share no_answer tone_gap"],
          ["prices", 0, "mom_12_1 mom_6_1 reversal_1m overnight_12m intraday_12m same_month max5 idio_vol_60d beta_252d near_high illiquidity div_month"],
          ["insider", 260, "net_buy_ratio_90d n_buyers_30d"],
          ["eightk", 65, "days_shift"]]
BOT_JOB = ["sue", "rev_sue", "ear", "post_earnings_return", "mom_12_1", "mom_6_1", "realized_vol_20d", "near_high", "tone_mgmt",
           "d_tone_answers", "net_buy_ratio_90d", "days_shift", "share_growth", "operating_profitability"]
CHOICES = {
    "D1": ["Ranks among members with a close of at least $5 as traded at the month end; the book then asks the same of the open on the day of the purchase.",
           "Training rows are stocks that could be bought: in the universe on the day of the purchase.",
           "Months are named by when the book is held: training January 2006 to November, December left out, first book January 2012.",
           "Penalty: the rank correlation of each of the last 24 training months, averaged; then refitted on all training months."],
    "D2": ["Same inputs, rows and months as D1.",
           "Fragile: 0.6% more training rows (stocks about to leave the universe in January) move t from 1.44 to 1.83."],
    "D3": ["mom_12_1, mom_6_1 and near_high keep their definition from the signal table, computed at the last close before entry.",
           "Two other readings also fail: the bot's own momentum windows give t 3.04 and CONFIRM -0.09%; the last month-end row gives t 2.62 and CONFIRM +0.01%, below zero after costs.",
           "Training target winsorized on the training rows; the result is on plain returns. Percent per trade of 5 sessions, quarters with at least 100 events.",
           "Long side: top fifth minus the average stock of the universe over the same sessions, no beta."],
    "A": ["The old scripts, unchanged, on the new panel and events; the coefficient is the script's own, in % per trade at its own horizon.",
          "Net: the coefficient in the expected direction minus 0.20%. Only a rough guide where the coefficient is an interaction or has controls.",
          "PRIMARY as in those scripts: from 2008, from 2010 for C2 and C3."],
    "A-AUDIT": ["The old script measures the slope over the rank of the score. real_fifths is the top minus the bottom fifth itself, returns winsorized at 1% and 99% as in PROTOCOL.md.",
                "Not out of sample after 2022: the shipped model was trained on about three years up to mid-2026."]}


# ---- shared ----

def rank(x):
    """Percentile rank of the known values, from -0.5 to 0.5; ties share a rank, unknown stays unknown."""
    out, ok = np.full(len(x), np.nan), np.isfinite(x)
    if ok.any():
        out[ok] = (rankdata(x[ok]) - 0.5) / ok.sum() - 0.5
    return out


def fit_ridge(X, y, month, clip=lambda rows: lambda v: v):
    """Penalty by rank correlation over the last 24 training months, after fitting on the months before; then refit on all."""
    late = month > np.unique(month)[-25]
    def skill(a):
        p = Ridge(alpha=a).fit(X[~late], clip(y[~late])(y[~late])).predict(X[late])
        return np.mean([spearmanr(p[month[late] == m], y[late][month[late] == m])[0] for m in np.unique(month[late])])
    return Ridge(alpha=max(PENALTIES, key=skill)).fit(X, clip(y)(y))


def control_books(P, M):
    """Level books on dollar volume over 252 sessions, mom_12_1 and idio_vol_60d."""
    px, dollars = pd.read_parquet(F / "prices.parquet", columns=["n", "s", "mom_12_1", "idio_vol_60d"]), np.nan_to_num(P["C"].astype(float) * P["V"])
    size = np.array([dollars[max(s - 251, 0):s + 1].sum(0) for s in M])
    X = {"size": np.where(size > 0, size, np.nan), **{c: B.as_known(P, px[px.s.isin(M)], c, M, 0) for c in ("mom_12_1", "idio_vol_60d")}}
    return {c: B.level_book(P, x, M)[0] for c, x in X.items()}


def verdict(d, sign=1):
    """PASS, LEAD or FAIL by the letter."""
    t, same = sign * d["primary"]["t"], sign * d["confirm"]["pct"] > 0
    paid = d["primary"]["net_pct"] > 0 and d["confirm"]["net_pct"] > 0
    hard = t >= 3.3 and all(sign * d[h] >= 2 for h in ("t_without_best_year", "t_one_later", "t_after_size_momentum_volatility"))
    return "PASS" if hard and same and paid else "LEAD" if t >= 2 and same and paid else "FAIL"


# ---- D1 and D2: one prediction per stock and month ----

def monthly_inputs(P, M):
    """Ranks [month end x stock x signal], unknown = 0; the rank of next month's return; and who is in the universe."""
    uni = P["member"][M] & (k.traded_open({**P, "O": P["C"]})[M] >= 5)                     # the close as it traded
    X = []
    for table, age, cols in INPUTS:
        d = pd.read_parquet(F / f"{table}.parquet", columns=["n", "s", *cols.split()])
        X += [np.nan_to_num(np.array([rank(r) for r in np.where(uni, B.as_known(P, d, c, M, age), np.nan)])).astype(np.float32) for c in cols.split()]
    Y = np.full(uni.shape, np.nan)
    for j, s in enumerate(M[:-1]):
        r = np.prod(1 + np.nan_to_num(P["OO"][s + 1:M[j + 1] + 1]), axis=0) - 1
        Y[j] = rank(np.where(uni[j] & P["ok"][s + 1], r, np.nan))
    return np.stack(X, -1), Y, uni


def walk_forward(X, Y, uni, hold, fit):
    """Refit every January on the months from January 2006 to November of the year before."""
    out, year = np.full(uni.shape, np.nan), hold.astype("datetime64[Y]").astype(int) + 1970
    for y in range(2012, 2027):
        rows = np.isfinite(Y) & ((hold >= np.datetime64("2006-01")) & (hold <= np.datetime64(f"{y - 1}-11")))[:, None]
        m = fit(X[rows], Y[rows], np.broadcast_to(hold.astype(int)[:, None], uni.shape)[rows])
        for j in np.where(year == y)[0]:
            out[j, uni[j]] = m.predict(X[j, uni[j]])
    return out


def long_side(P, X, when):
    """The top fifth of book.level_book alone."""
    r, cost, held = np.full(len(P["OO"]), np.nan), np.zeros(len(P["OO"])), np.zeros(X.shape[1])
    for j, s in enumerate(when[:-1]):
        good = np.where(np.isfinite(np.where(P["ok"][s + 1], X[j], np.nan)))[0]
        w = np.zeros(X.shape[1])
        if len(good) >= 100:
            m = int(len(good) * 0.2)
            w[good[np.lexsort((P["jitter"][good], X[j][good]))][-m:]] = 1 / m
            cost[s + 1] = B.COST * np.abs(w - held).sum()
            for t in range(s + 1, when[j + 1] + 1):
                R = np.nan_to_num(P["OO"][t])
                r[t] = w @ R
                w = w * (1 + R)
        held = w
    return B.monthly(P, r), B.monthly(P, np.where(np.isfinite(r), cost, np.nan))


def monthly_result(P, M, X, books):
    def num(r, c, span, factors=None):
        a = B.alpha(P, r, c, span, factors)
        return {"pct": round(a["pct"], 3), "t": round(a["t"], 2), "net_pct": round(a["pct"] - a["cost_pct"], 3), "periods": a["months"], "from": span[0]}
    first, later = ("2012-01", "2022-12"), ("2023-01", "2026-11")
    (r, c), own = B.level_book(P, X, M), long_side(P, X, M)
    d = {"expected": "+", "primary": num(r, c, first), "confirm": num(r, c, later), "long_only_primary": num(*own, first), "long_only_confirm": num(*own, later),
         "trades_or_names": int(np.median([m for m in (np.isfinite(X) & P["ok"][M + 1]).sum(1) if m]) * 0.2)}
    p = r[(r.index >= np.datetime64(first[0])) & (r.index <= np.datetime64(first[1]))]
    best = (p - B.alpha(P, r, c, first)["beta"] * B.monthly(P, P["all"]).reindex(p.index)).groupby(p.index.year).sum().idxmax()
    late = np.vstack([np.full((1, X.shape[1]), np.nan), X[:-1]])
    return {**d, "best_year": int(best), "t_without_best_year": num(p[p.index.year != best], c, first)["t"],
            "t_one_later": num(*B.level_book(P, late, M), first)["t"], "t_after_size_momentum_volatility": num(r, c, first, books)["t"]}


# ---- D3: one prediction per earnings event ----

def event_inputs(P, momentum="table"):
    """The events of core.event_frame with the 14 signals, all known at the close of t+1, one night before the entry."""
    e = k.event_frame(P, pd.read_parquet(k.OUT / "events.parquet"))
    t, n, C = e.t.to_numpy() + 1, e.n.to_numpy(), P["C"].astype(float)
    at = lambda A, lag: np.where(t - lag >= 0, A[np.maximum(t - lag, 0), n], np.nan)
    window = lambda A, days: np.array([np.where(t - i >= 0, A[np.maximum(t - i, 0), n], np.nan) for i in range(days)])
    e["post_earnings_return"] = at(C, 0) / at(C, 1) - 1
    if momentum == "table":                                     # as in the signal table; "bot" = the bot's own windows
        e["mom_12_1"], e["mom_6_1"] = (at(P["TRC"], 21) / at(P["TRC"], back) - 1 for back in (252, 126))
    else:
        e["mom_12_1"], e["mom_6_1"] = (at(C, 21) / at(C, back) - 1 for back in (273, 147))
    days, year = window(P["R"], 20), window(C, 252)
    e["realized_vol_20d"] = np.where(np.isfinite(days).sum(0) >= 15, np.nanstd(days, axis=0, ddof=1), np.nan)
    e["near_high"] = np.where(np.isfinite(year).sum(0) >= 200, at(C, 0) / np.nanmax(year, axis=0), np.nan)
    for table, age, cols in INPUTS:
        for c in set(cols.split()) & set(BOT_JOB) - set(e.columns):
            d = pd.read_parquet(F / f"{table}.parquet", columns=["n", "s", c]).dropna().astype({"n": "int64", "s": "int64"}).sort_values("s")
            q = pd.DataFrame({"n": n.astype("int64"), "s": t.astype("int64"), "i": np.arange(len(e))}).sort_values("s", kind="stable")
            v = pd.merge_asof(q, d.assign(seen=d.s), on="s", by="n").sort_values("i")
            e[c] = v[c].where(v.s - v.seen <= age).to_numpy()
    for c in BOT_JOB:
        e["r_" + c] = k.prior_rank(e, c)
    e["jitter"] = np.random.default_rng(0).random(len(e))
    return e


def fifths(e, score, y, least=100):
    """Per quarter: the average y of the top and of the bottom fifth."""
    out = {}
    for q, g in e[["q", "jitter", score, y]].dropna().sort_values([score, "jitter"]).groupby("q"):
        m = int(len(g) * 0.2)
        if len(g) >= least:
            out[q] = {"top": g[y].iloc[-m:].mean(), "bottom": g[y].iloc[:m].mean(), "each": m}
    return pd.DataFrame(out).T


def predict_events(e):
    X, y, year = e[["r_" + c for c in BOT_JOB]].fillna(0).to_numpy(), e.y5.to_numpy(), e.d.dt.year.to_numpy()
    month, out = year * 12 + e.d.dt.month.to_numpy(), np.full(len(e), np.nan)
    def clip(rows):
        lo, hi = np.quantile(rows, [0.01, 0.99])
        return lambda v: np.clip(v, lo, hi)
    for Y in range(2010, 2027):
        train = (month >= 2006 * 12 + 1) & (month <= (Y - 1) * 12 + 11) & np.isfinite(y)
        out[year == Y] = fit_ridge(X[train], y[train], month[train], clip).predict(X[year == Y])
    return out


def universe_over(P, t, H, entry):
    """The average stock of the universe from the open of t+entry to the close of t+entry-1+H."""
    a, z = np.unique(t) + entry, np.unique(t) + entry - 1 + H
    avg = {i - entry: np.nanmean(P["TRC"][j, P["ok"][i]] / P["TRO"][i, P["ok"][i]] - 1) for i, j in zip(a, z) if j < len(P["dates"])}
    return pd.Series(t).map(avg).to_numpy()


def quarterly_t(P, x, books):
    """Ordinary t of what is left of a quarterly series after the universe, size, momentum and volatility."""
    f = pd.DataFrame({"all": B.monthly(P, P["all"]), **books})
    f = np.column_stack([np.ones(len(x)), f.groupby(pd.PeriodIndex(f.index, freq="Q")).sum().reindex(x.index)])
    b = np.linalg.lstsq(f, x.to_numpy(float), rcond=None)[0]
    u = x.to_numpy(float) - f @ b
    return b[0] / np.sqrt(u @ u / (len(x) - f.shape[1]) * np.linalg.inv(f.T @ f)[0, 0])


def line(x, cost, start):
    return {"pct": round(100 * x.mean(), 3), "t": round(k.plain_t(x), 2), "net_pct": round(100 * (x.mean() - cost), 3), "periods": len(x), "from": start[:7]}


def event_result(P, e, score, books, H, primary):
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e = e.assign(own=k.fwd(P, t, n, H, beta=np.zeros(len(e))) - universe_over(P, t, H, 2), late=k.fwd(P, t, n, H, entry=3, beta=e.beta.to_numpy()))
    d = {"expected": "+"}
    for name, span in (("primary", primary), ("confirm", k.CONFIRM)):
        q = k.between(e, span)
        f = fifths(q, score, f"y{H}")
        x = f.top - f.bottom
        d[name], d[f"long_only_{name}"] = line(x, ROUND_TRIP, span[0]), line(fifths(q, score, "own").top, ROUND_TRIP / 2, span[0])
        if name == "primary":
            best, late = x.groupby(x.index.year).sum().idxmax(), fifths(q, score, "late")
            d.update(trades_or_names=int(f.each.median()), best_year=int(best), t_without_best_year=round(k.plain_t(x[x.index.year != best]), 2),
                     t_one_later=round(k.plain_t(late.top - late.bottom), 2), t_after_size_momentum_volatility=round(quarterly_t(P, x, books), 2))
    return d


# ---- Part A: the old scripts ----

def old_scripts(bot):
    """Run the unchanged scripts on today's panel and events. Returns their results and every event table they measured."""
    here, seen, slopes = Path(k.__file__).resolve().parent, {}, k.fama_macbeth
    def watch(df, y, xs, period, min_n=100, winsor=(0.01, 0.99)):
        part = "confirm" if df.d.min() >= pd.Timestamp(k.CONFIRM[0]) else "primary"
        key = (Path(sys.argv[0]).stem, part, y, *xs)
        if min_n == 100:
            seen.setdefault(key, df)                                                        # each script measures the full universe first
        return slopes(df, y, xs, period, min_n, winsor)
    newey_west, argv = k.nw_t, sys.argv                                                     # both are put back below
    k.fama_macbeth = watch
    k.nw_t = lambda b, lags=4: (np.nanmean(b), k.plain_t(b), int(np.isfinite(b).sum())) if np.isfinite(b).sum() >= 8 else (np.nan, np.nan, 0)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(here, Path(tmp) / "signals", ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("model_audit.py", "test_queue.json"):
            shutil.copy(here.parent / f, tmp)
        (Path(tmp) / "results").mkdir()
        res = {}
        for script in ("test_pead", "test_attention", "test_community", "test_combined", "test_history"):
            sys.argv = [script, str(bot)] if script == "test_combined" else [script]
            runpy.run_path(f"{tmp}/signals/{script}.py", run_name="__main__")
            gc.collect()                                                                    # each script loads the panel again
            r = json.loads((Path(tmp) / "results" / f"{script[5:]}.json").read_text())
            res.update(r if isinstance(r, dict) else {x["id"]: x for x in r})
        sys.argv = ["model_audit", str(bot), f"{tmp}/results/audit.json"]
        runpy.run_path(f"{tmp}/model_audit.py", run_name="__main__")
        res["audit"] = json.loads((Path(tmp) / "results/audit.json").read_text())
    k.fama_macbeth, k.nw_t, sys.argv = slopes, newey_west, argv
    return res, seen


def part_a(P, books, bot):
    res, seen = old_scripts(bot)
    audit, out = res.pop("audit"), {}
    for i, r in res.items():
        if "incumbent" in i:
            continue
        sign, d = 1 if r["sign"] == "positive" else -1, {"expected": "+" if r["sign"] == "positive" else "-"}
        for s in ("primary", "confirm"):
            d[s] = {"pct": r[s]["coef_pct"], "t": r[s]["t"], "net_pct": round(sign * r[s]["coef_pct"] - 100 * ROUND_TRIP, 3), "periods": r[s]["periods"],
                    "from": "2023-01" if s == "confirm" else "2010-01" if i[:2] in ("C2", "C3") else "2008-01"}
        out[i.split("_")[0]] = d
    d = out["AUDIT"] = {"expected": "+"}
    for s, name, n in (("primary", "top1000 2008-2022", 60), ("confirm", "top1000 2023-2026", 16)):
        pct = audit[name]["top_minus_bottom_5d_pct"]
        d[s] = {"pct": pct, "t": audit[name]["t_5d"], "net_pct": round(pct - 100 * ROUND_TRIP, 3), "periods": n, "from": "2023-01" if s == "confirm" else "2008-01"}
    shuffled = np.random.default_rng(0)
    for i, script, y, x, entry, H in (("E01", "test_pead", "y20", "sue_r", 2, 20), ("S1", "test_community", "s1_y15", "sue_r", 7, 15), ("AUDIT", "model_audit", "y5", "r", 2, 5)):
        for s in ("primary", "confirm"):                                                    # one score decides: its top fifth can be held alone
            e, start = seen[(script, s, y, x)], out[i][s]["from"]
            t, n, cut = e.t.to_numpy(), e.n.to_numpy(), e.groupby("q")[y]
            e = e.assign(jitter=shuffled.random(len(e)), own=k.fwd(P, t, n, H, entry=entry, beta=np.zeros(len(e))) - universe_over(P, t, H, entry),
                         y=e[y].clip(cut.transform("quantile", 0.01), cut.transform("quantile", 0.99)))
            out[i][f"long_only_{s}"] = line(fifths(e, x, "own").top, ROUND_TRIP / 2, start)
            if i == "AUDIT":
                f = fifths(e, x, "y")
                out[i][f"real_fifths_{s}"] = line(f.top - f.bottom, ROUND_TRIP, start)
    for i, xs, H in (("S2", ("run_r", "sue_r", "ear_r"), 5), ("S5", ("sue_x_n", "sue_r", "n_r"), 20)):
        e, sign = seen[("test_community", "primary", f"y{H}", *xs)], 1 if out[i]["expected"] == "+" else -1
        b = k.fama_macbeth(e, f"y{H}", list(xs), "q")[xs[0]]
        best = (sign * b).groupby(b.index.year).sum().idxmax()
        late = e.assign(late=k.fwd(P, e.t.to_numpy(), e.n.to_numpy(), H, entry=3, beta=e.beta.to_numpy()))
        out[i].update(best_year=int(best), t_without_best_year=round(k.plain_t(b[b.index.year != best]), 2),
                      t_one_later=round(k.plain_t(k.fama_macbeth(late, "late", list(xs), "q")[xs[0]]), 2), t_after_size_momentum_volatility=round(quarterly_t(P, b, books), 2))
    for i, d in out.items():
        d["verdict"], d["choices"] = verdict(d, 1 if d["expected"] == "+" else -1), CHOICES["A"] + CHOICES.get("A-" + i, [])
    return {"A-" + i: d for i, d in out.items()}


def main(bot, out="batch6_models.json", *parts):
    warnings.filterwarnings("ignore")
    parts, res = parts or ("D1", "D2", "D3", "A"), {}
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))
    M = B.last_sessions(P)
    M = M[P["dates"][M] >= np.datetime64("2005-12-01")]
    books = control_books(P, M)
    if {"D1", "D2"} & set(parts):
        X, Y, uni = monthly_inputs(P, M)
        trees = lambda x, y, month: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200, l2_regularization=1,
                                                                  random_state=0, early_stopping=False).fit(x, y)
        for name, fit in (("D1", fit_ridge), ("D2", trees)):
            if name in parts:
                res[name] = monthly_result(P, M, walk_forward(X, Y, uni, P["dates"][M + 1].astype("datetime64[M]"), fit), books)
        del X
    if "D3" in parts:
        e = event_inputs(P)
        e["score"] = predict_events(e)
        for name, H in (("D3", 5), ("D3_20_sessions", 20)):
            res[name] = event_result(P, e, "score", books, H, ("2010-01-01", "2022-12-31"))
    for name, d in res.items():
        d["verdict"], d["choices"] = verdict(d) if name != "D3_20_sessions" else "reported as well", CHOICES[name[:2]]
    if "A" in parts:
        with open(os.devnull, "w") as quiet:
            keep, sys.stdout = sys.stdout, quiet
            try:
                res.update(part_a(P, books, Path(bot)))
            finally:
                sys.stdout = keep
    for name, d in res.items():
        p, q = d["primary"], d["confirm"]
        print(f"{name:15s}{d['expected']} {p['from']} {p['periods']:3d} {p['pct']:+.3f} t {p['t']:+.2f} net {p['net_pct']:+.3f} | {q['pct']:+.3f} t {q['t']:+.2f} net {q['net_pct']:+.3f} | {d['verdict']}",
              {h: v for h, v in d.items() if h.startswith("t_") or h == "best_year"}, d.get("long_only_primary", ""))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
