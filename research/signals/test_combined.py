"""Batch 3: composite of every signal, plus two walk-forward challenger models.

Rules: ../PROTOCOL-batch3.md. All features are known by the close of session d+1, one
session before the d+2 entry. Needs scikit-learn on top of the usual requirements.

Run: SIGNAL_OUT_DIR=<panel dir> python test_combined.py <path to ai-trading-bot>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import core as k

SIGNS = {"sue": 1, "ear": 1, "max5": -1, "sue_sec": 1, "avol": 1, "gap": 1, "past3": 1, "run": -1, "near": 1, "prev": -1}
BOT = ["sue", "post_earnings_return", "mom_12_1", "mom_6_1", "realized_vol_20d"]
WF_PRIMARY = ("2010-01-01", k.PRIMARY[1])


def block(A, t, n, lo, hi):
    """Rows of A for sessions t-lo .. t-hi, one column per event; NaN where history is short."""
    rows = np.arange(-lo, -hi + 1)[:, None] + t
    return np.where(rows >= 0, A[np.maximum(rows, 0), n], np.nan)


def add_features(P, e, sec):
    t, n, C, R, spy = e.t.to_numpy(), e.n.to_numpy(), P["C"], P["R"], P["spy"]
    nan = lambda f, *a, **kw: _quiet(f, *a, **kw)  # noqa: E731
    e["max5"] = nan(lambda: np.sort(np.nan_to_num(block(R, t, n, 26, 6), nan=-9), axis=0)[-5:].mean(0))
    e["sue_sec"] = e.groupby("sector", dropna=False, group_keys=False).apply(
        lambda g: pd.Series(k.prior_rank(g, "sue", min_n=10), index=g.index), include_groups=False)
    e["avol"] = nan(lambda: np.log(np.nanmean(block(P["V"], t + 1, n, 1, 0), 0) / np.nanmean(block(P["V"], t, n, 60, 6), 0)))
    e["run"] = (P["TRC"][t - 6, n] / P["TRC"][np.maximum(t - 252, 0), n]) - (P["TRC"][t - 6, spy] / P["TRC"][np.maximum(t - 252, 0), spy])
    e["near"] = nan(lambda: C[t - 1, n] / np.nanmax(block(C, t, n, 252, 1), 0))
    # N01: the louder of the two reaction sessions, then three agree / disagree flags
    base = nan(lambda: np.nanmean(block(P["V"], t, n, 60, 1), 0))
    base = np.where(base > 0, base, np.nan)
    s = np.where(P["V"][t, n] >= P["V"][t + 1, n], t, t + 1)
    gap = P["O"][s, n] / C[s - 1, n] - P["O"][s, spy] / C[s - 1, spy]
    day = C[s, n] / P["O"][s, n] - C[s, spy] / P["O"][s, spy]
    g = np.sign(gap) * (np.abs(gap) >= 0.5 * nan(lambda: np.nanstd(block(R, t, n, 60, 1), 0)))
    e["rv"] = P["V"][s, n] / base
    mom = nan(lambda: np.nansum(np.log1p(block(R, t, n, 252, 21)) - np.log1p(block(sec, t, n, 252, 21)), 0))
    e["gap"] = g * ((np.sign(day) == g).astype(int) + (k.prior_rank(e, "rv") > 0) + (np.sign(mom) == g) - 1.5)
    # own history of reactions, each scaled by the volatility before that print
    e["z"] = e.ear / nan(lambda: np.nanstd(block(R, t, n, 60, 1), 0))
    h = e.sort_values(["symbol", "t"]).groupby("symbol")
    e["prev"] = h.ear.shift(1)
    # The sum itself, as registered. The first run multiplied it by sign(current reaction), which
    # suits N04's sign-flipped label but not a composite that predicts the plain return.
    e["past3"] = h.z.shift(1) + h.z.shift(2) + h.z.shift(3)
    e["post_earnings_return"] = C[t + 1, n] / C[t, n] - 1
    a = np.maximum(t + 1 - 21, 0)
    e["mom_12_1"], e["mom_6_1"] = C[a, n] / C[np.maximum(t - 272, 0), n] - 1, C[a, n] / C[np.maximum(t - 146, 0), n] - 1
    e["realized_vol_20d"] = nan(lambda: np.nanstd(block(R, t + 1, n, 19, 0), 0, ddof=1) * 252 ** .5)
    return e


def _quiet(f):
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return f()


def walk_forward(P, e, cols, make):
    """Fit on events whose 20-session label closed 5+ sessions before each test year."""
    out = pd.Series(np.nan, index=e.index)
    X, y = e[cols].fillna(0.0).to_numpy(float), k.xrank(e, "y20", "q").to_numpy()
    yr, picks = e.d.dt.year.to_numpy(), {}
    for Y in range(2010, 2027):
        start = int(np.searchsorted(P["dates"], np.datetime64(f"{Y}-01-01")))
        tr, te = (e.t.to_numpy() + 21 + 5 < start) & np.isfinite(y), yr == Y
        if te.any():
            model, picks[Y] = make(X[tr], y[tr], yr[tr], Y)
            out[te] = model.predict(X[te])
    return out, picks


def make_ridge(X, y, yr, Y):
    fit, val, best = yr < Y - 2, yr >= Y - 2, None
    for a in (10, 100, 1000, 10000):
        c = np.corrcoef(Ridge(alpha=a).fit(X[fit], y[fit]).predict(X[val]), y[val])[0, 1]
        if best is None or c > best[0]:
            best = (c, a)
    return Ridge(alpha=best[1]).fit(X, y), best[1]


def make_trees(X, y, yr, Y):
    m = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.03, min_samples_leaf=500,
                                      l2_regularization=10, early_stopping=False, random_state=0)
    return m.fit(X, y), None


def main(repo):
    P, ev = k.load()
    e = k.event_frame(P, ev)
    e = e[(e.t >= 280) & (e.t + 2 < len(P["dates"]))].reset_index(drop=True)
    e = add_features(P, e, k.sector_ex_self(P, ev))
    for c in dict.fromkeys([*SIGNS, *BOT]):
        e["r_" + c] = e.sue_sec if c == "sue_sec" else k.prior_rank(e, c)
    e["composite"] = sum(s * e["r_" + c].fillna(0) for c, s in SIGNS.items()) / len(SIGNS)
    cols = ["r_" + c for c in dict.fromkeys([*SIGNS, *BOT])]
    e["ridge"], pen = walk_forward(P, e, cols, make_ridge)
    e["trees"], _ = walk_forward(P, e, cols, make_trees)
    m = json.load(open(Path(repo) / "data/model.json"))
    e["shipped"] = sum(m["weights"][f] * e[f].clip(-10, 10).fillna(0) for f in BOT)
    k.HURDLE, res = 2.9, []
    for id_, col, span in (("C1_COMPOSITE", "composite", k.PRIMARY), ("C2_RIDGE", "ridge", WF_PRIMARY),
                           ("C3_TREES", "trees", WF_PRIMARY), ("incumbent (audit only)", "shipped", WF_PRIMARY)):
        d = e.dropna(subset=[col]).copy()
        d["x"] = k.xrank(d, col, "q")
        r = {"id": id_, **k.report(d, "y20", ["x"], "x", "positive", spans=(span, k.CONFIRM))}
        r["horizons"] = {H: {q: k.report(d, f"y{H}", ["x"], "x", "positive", spans=(span, k.CONFIRM))[q] for q in ("primary", "confirm")} for H in k.HORIZONS}
        r["ex_technology"] = k.report(d[d.sector != "Technology"], "y20", ["x"], "x", "positive", spans=(span, k.CONFIRM))["primary"]
        r["bot72"] = k.report(d[d.bot72], "y20", ["x"], "x", "positive", min_n=30, spans=(span, k.CONFIRM))["primary"]
        res.append(r)
        print(f"{id_:24} PRIMARY {r['primary']['coef_pct']:+.2f}% t {r['primary']['t']:+.2f} | CONFIRM "
              f"{r['confirm']['coef_pct']:+.2f}% t {r['confirm']['t']:+.2f} | {r['verdict']}")
    print("ridge penalties", pen)
    print("feature coverage", e[cols].notna().mean().round(2).to_dict())
    Path(__file__).resolve().parent.parent.joinpath("results/combined.json").write_text(json.dumps(res, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
