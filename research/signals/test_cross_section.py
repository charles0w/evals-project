"""Tests D01-D04 (monthly cross-section) and M01 (volatility-scaled exposure).

Specs: ../test_queue.json. Rules: ../PROTOCOL.md. Entries in CHOICES were fixed before the first run, except those marked
CORRECTED: they were changed after comparison with an independent rebuild, on wording and input data only, not on results.
Run: SIGNAL_OUT_DIR=<panel dir> SIGNAL_DATA_DIR=<dataset dir> python test_cross_section.py
"""
import json
import os
from functools import partial
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import core as k
from panel import BOT72

DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
HERE = Path(__file__).resolve().parent
HORIZONS = (5, 10, 21, 60)
MIN_STOCKS, MIN_BOT = 200, 30
SPLICE = 3.0                                                 # a one-day return above +300% is two securities, not a gain
SHARE_FIX = {"GOLD": np.nan, "RCIT": np.nan, "SNDK": 8.0}    # see CHOICES["D02"]

COMMON = [
    "Score uses data up to the close of session t; entry is the open of t+1 and exit the close of t+H.",
    "Sector-relative label = stock return minus the mean return of the other eligible stocks in its sector over the "
    "same window (at least 5 peers). CORRECTED: peer returns are no longer clipped first; the spec has no such step.",
    "Universe = member flag (top 1,000 by prior-calendar-year dollar volume), a known sector, and an entry price of at "
    "least $5 as traded, with later splits undone. CORRECTED: the price is the entry open, as the protocol says; it was "
    "the close before.",
    "CORRECTED: sectors come from the profile file. Taking them from the events file dropped 31 member stocks that have "
    "no announcement on file, such as CCEP, UL, SNY and RIO.",
    "CORRECTED: a one-day total return above +300% joins two different securities, and any window crossing it is missing. "
    "Among member stocks that is PARA (2021-02-12, another company), CHRD (2020-11-20) and WOLF (2025-09-29, both new "
    "shares after bankruptcy). The largest genuine member day is +177%.",
    "Daily and calendar-month sector returns use core.sector_ex_self (daily, equal weight, excluding the stock).",
]
MONTH_END = "Evaluated at the last session of each calendar month, one cross-section per month."
ZSCORE = ("z = standardise across the month's stocks, then clip at +/-3. CORRECTED: inputs were first clipped at the monthly "
          "1%/99%, which the spec does not say.")
CHOICES = {
    "D01": COMMON + [
        "Evaluated every 21 sessions from the first session of 2008; each evaluation date is one period.",
        "EAR12 sums daily (stock - sector) returns over windows lying fully inside sessions t-251..t; needs 3+ windows.",
        "MOM_ex compounds the stock's daily total returns over t-251..t-21, skipping those window days.",
    ],
    "D02": COMMON + [
        MONTH_END, ZSCORE,
        "The coefficient is per unit of z x z, not a top-to-bottom spread, because the spec defines Score in z units. "
        "The cost check converts it with the average top-decile minus bottom-decile gap in Score.",
        "Shares outstanding = latest count dated at least 90 calendar days before t, at most 365 days older than that. "
        "The dates are period ends or cover dates, not filing dates, so a shorter lag could use an unpublished count.",
        "CORRECTED: R21 is built exactly like the label (window return minus the mean of the other eligible stocks), "
        "because the spec uses the same words for both. It compounded daily sector returns before.",
        "CORRECTED: volume and shares are put on the same split basis, as the spec says. Counts that missed a later split "
        "are multiplied by it when that makes them match the neighbouring count (KLAC, HDB and others), and SNDK's by 8.",
        "CORRECTED: turnover is missing for GOLD (Barrick's volume over another company's 14 million shares) and RCIT (a "
        "unit error, up to 530 times its shares traded per day).",
        "'2019 onward' = 2019-01-01 to 2026-11-30, so CONFIRM (2023 on) is a subset of the verdict sample.",
    ],
    "D03": COMMON + [
        MONTH_END,
        "t is the month being predicted: fit on months t-36..t-1 (all 36 required, with intercept), sum residuals over "
        "t-12..t-2, divide by the standard deviation of those 11 residuals.",
        "Primary = mean monthly Spearman rank IC x 100. The slope on the percentile-ranked score is used for the cost check.",
        "T-bill = 3-month constant-maturity yield / 252 per session.",
    ],
    "D04": COMMON + [
        MONTH_END, ZSCORE,
        "Label = 21-session return minus the universe mean (absorbed by the monthly intercept), not sector-relative.",
        "CORRECTED: '21-day sector return' includes the stock, because the spec writes 'sector-ex-self' only in part (a). "
        "Both are means of 21-day returns. Seasonality uses the calendar month after t, from the prior "
        "10 years with at least 5 present. All four parts are required.",
        "The composite is percentile-ranked before the regression, as the protocol requires for scores.",
        "'2022 onward' = 2022-01-01 to 2026-11-30, so CONFIRM (2023 on) is a subset of the verdict sample.",
        "Hold-band rule: equal weight, rebalanced monthly at the open, cost charged on every dollar bought or sold.",
    ],
    "M01": [
        "sigma = pandas ewm(halflife=20).std() of SPY daily total returns x sqrt(252), shifted one session.",
        "T-bill = previous day's 3-month yield / 252. Rescaling constant exposure leaves its Sharpe unchanged.",
        "t = Sharpe difference / standard deviation across 10,000 paired bootstrap draws of whole calendar months.",
        "PASS also needs the difference to stay positive after 5 bp per unit of exposure traded (10 bp round trip).",
        "Simulated bot trades = long every bot72 announcement with SUE > 0, open of d+2, 5 sessions, equal weight. "
        "Five sessions because the bot's own ledger mostly holds 3 to 5.",
    ],
}

UNITS = {
    "D01": "percent, top to bottom of the ranked score", "D02": "percent per unit of z(R21) x z(TO)",
    "D03": "Spearman rank IC x 100", "D04": "percent, top to bottom of the ranked score",
    "M01": "Sharpe ratio difference (not percent)",
}


# ---- inputs ----

def split_events():
    """(symbol, date, new shares per old share) for every split on file."""
    rows = duckdb.sql(f"""select symbol, cast(report_date as date), split_factor
        from '{DATA / 'stock_split_events.parquet'}'""").fetchall()
    return [(s, np.datetime64(d), float(f.split(":")[0]) / float(f.split(":")[1])) for s, d, f in rows]


def cut_splices(P):
    """Blank one-day returns that join two different securities, and number the stretches between them."""
    jump = P["R"] > SPLICE
    P["R"] = np.where(jump, np.nan, P["R"])
    P["stretch"] = np.cumsum(jump, axis=0, dtype=np.int8)


def unbroken(P, a, b, n, r):
    """r, or missing where a splice falls between sessions a and b."""
    return np.where(P["stretch"][a, n] == P["stretch"][b, n], r, np.nan)


def sector_map():
    """Today's sector of every company, with or without an announcement on file."""
    s = duckdb.sql(f"select symbol, sector from '{DATA / 'stock_profile.parquet'}'").df()
    return s[~s.sector.isin(["", "NaN"])]


def share_counts():
    """Share counts on the same split basis as volume.

    The file holds a month-end and a cover-date series, and for some splits only one of them was restated. A count that
    matches its nearest neighbour in the other series only after applying the later splits missed those splits.
    """
    sh = duckdb.sql(f"""select symbol, cast(report_date as timestamp) known, shares_outstanding::double shares
        from '{DATA / 'stock_shares_outstanding.parquet'}' where shares_outstanding > 0 order by known""").df()
    sh["known"] = sh.known.astype("datetime64[ns]")
    later, rows, day = np.ones(len(sh)), sh.groupby("symbol").indices, sh.known.to_numpy()
    for s, d, f in split_events():
        if s in rows:
            later[rows[s]] *= np.where(day[rows[s]] < d, f, 1)
    sh["later"], sh["i"], month_end, fixed = later, np.arange(len(sh)), sh.known.dt.is_month_end, sh.shares.copy()
    for kind in (True, False):
        other = sh.loc[month_end != kind, ["symbol", "known", "shares"]].rename(columns={"shares": "other"})
        m = pd.merge_asof(sh[month_end == kind], other, on="known", by="symbol", direction="nearest",
                          tolerance=pd.Timedelta(days=100))
        m = m[(np.abs(np.log(m.later)) > np.log(1.2)) & (np.abs(np.log(m.other / m.shares / m.later)) < 0.15)]
        fixed[m.i] = (m.shares * m.later).to_numpy()
    return sh[["symbol", "known"]].assign(shares=fixed * sh.symbol.map(SHARE_FIX).where(sh.symbol.isin(SHARE_FIX), 1.0))


def shares_known(df, lag=90, stale=365):
    """Latest split-adjusted share count dated at least `lag` days before each row's date."""
    left = pd.DataFrame({"symbol": df.symbol, "known": df.d - pd.Timedelta(days=lag), "i": np.arange(len(df))})
    m = pd.merge_asof(left.astype({"known": "datetime64[ns]"}).sort_values("known"), share_counts(), on="known",
                      by="symbol", tolerance=pd.Timedelta(days=stale))
    return m.sort_values("i").shares.to_numpy()


def tbill(P):
    """Daily T-bill return, using the yield known the previous session."""
    y = duckdb.sql(f"""select cast(report_date as timestamp) d, bc_3month::double y
        from '{DATA / 'daily_treasury_yield.parquet'}' where bc_3month is not null order by d""").df()
    return y.set_index("d").y.reindex(pd.DatetimeIndex(P["dates"]), method="ffill").shift(1).to_numpy() / 252


def month_ends(P):
    m = P["dates"].astype("datetime64[M]")
    return np.where(np.append(m[1:] != m[:-1], True))[0]


def cross_section(P, price, code, tech, grid):
    """One row per eligible stock and evaluation session, with raw (r) and sector-relative (y) labels."""
    grid = grid[grid + 1 < len(P["dates"])]                  # the entry open must exist
    ok = [P["member"][t] & np.isfinite(P["C"][t]) & (price[t + 1] >= 5) & (code >= 0) for t in grid]
    n = np.concatenate([np.where(o)[0] for o in ok])
    t = np.repeat(grid, [o.sum() for o in ok])
    df = pd.DataFrame({"t": t, "n": n, "d": pd.to_datetime(P["dates"][t]), "symbol": P["symbols"][n], "sec": code[n]})
    df["month"], df["tech"], df["bot72"] = df.d, df.sec == tech, df.symbol.isin(BOT72)
    for H in HORIZONS:
        last = np.minimum(t + H, len(P["dates"]) - 1)
        df[f"r{H}"] = unbroken(P, t + 1, last, n, k.fwd(P, t, n, H, entry=1, beta=0.0))
        df[f"y{H}"] = df[f"r{H}"] - peer_mean(df, df[f"r{H}"])
    return df


# ---- small helpers ----

def peer_mean(df, x, least=5):
    """Mean of x over the other eligible stocks of the same sector and session."""
    g = x.groupby([df.t, df.sec])
    peers = g.transform("count") - x.notna()
    return ((g.transform("sum") - x.fillna(0)) / peers).where(peers >= least)


def zscore(df, x):
    x = pd.Series(np.asarray(x, float), index=df.index)
    g = x.groupby(df.t)
    return ((x - g.transform("mean")) / g.transform("std")).clip(-3, 3)


def last21(M, df):
    """21 x rows: the values of M over sessions t-20..t for each row's stock."""
    return M[df.t.to_numpy() - np.arange(20, -1, -1)[:, None], df.n.to_numpy()]


def trailing21(P, df):
    """Each stock's total return over the last 21 sessions."""
    t, n = df.t.to_numpy(), df.n.to_numpy()
    return pd.Series(unbroken(P, t - 21, t, n, P["TRC"][t, n] / P["TRC"][t - 21, n] - 1), index=df.index)


def residuals(y, a, b):
    """OLS residuals of each column of y on an intercept and the matching columns of a and b."""
    y, a, b = (v - v.mean(0) for v in (y, a, b))
    saa, sbb, sab, say, sby = ((p * q).sum(0) for p, q in ((a, a), (b, b), (a, b), (a, y), (b, y)))
    det = saa * sbb - sab ** 2
    return y - a * (sbb * say - sab * sby) / det - b * (saa * sby - sab * say) / det


def monthly_returns(P, S, me):
    """Calendar-month total returns of stocks and their sectors; row j is the month ending at me[j]."""
    c = pd.DataFrame(P["TRC"]).ffill(limit=5).to_numpy()[me]
    stock, sector = np.full(c.shape, np.nan), np.full(c.shape, np.nan)
    stock[1:] = unbroken(P, me[:-1], me[1:], slice(None), c[1:] / c[:-1] - 1)
    for j in range(1, len(me)):
        w = S[me[j - 1] + 1:me[j] + 1]
        sector[j] = np.where(np.isfinite(w).sum(0) >= 15, np.exp(np.nansum(np.log1p(w), 0)) - 1, np.nan)
    return c, stock, sector


# ---- evaluation ----

def slopes(df, y, xs, min_n):
    b = k.fama_macbeth(df, y, xs, "month", min_n)
    return b[xs[0]] if len(b) else pd.Series(dtype=float)


def rank_ic(df, y, xs, min_n):
    """Monthly Spearman correlation between the score and the label."""
    g = df[["month", y, xs[0]]].dropna().groupby("month")
    return pd.Series({m: v[xs[0]].rank().corr(v[y].rank()) for m, v in g if len(v) >= min_n}, dtype=float)


def stat(df, y, xs, span, fit=slopes, min_n=MIN_STOCKS):
    sub = k.between(df, span)
    m, t, T = k.nw_t(fit(sub, y, xs, min_n))
    clean = [None if not np.isfinite(v) else round(float(v), d) for v, d in ((100 * m, 3), (t, 2))]
    return {"coef_pct": clean[0], "t": clean[1], "periods": T, "n": int(sub[[y, *xs]].dropna().shape[0])}


def evaluate(sid, df, xs, primary=k.PRIMARY, fit=slopes, label="y", spread=1.0, extra_spans=()):
    """Primary coefficient with its verdict, then the descriptive cuts. `spread` turns it into top minus bottom."""
    spans = {"primary": primary, "confirm": k.CONFIRM}
    res = {key: stat(df, f"{label}21", xs, span, fit) for key, span in spans.items()}
    p, c = res["primary"], res["confirm"]
    top_bottom = stat(df, f"{label}21", xs, primary)["coef_pct"] / 100 * spread
    res["verdict"] = k.verdict("positive", (top_bottom, p["t"], p["periods"]), (c["coef_pct"], c["t"], c["periods"]))
    res["top_minus_bottom_pct"] = round(100 * top_bottom, 3)
    cuts = {"bot72": (df[df.bot72], MIN_BOT), "ex_technology": (df[~df.tech], MIN_STOCKS)}
    for key, span in spans.items():
        res[f"horizons_{key}"] = {H: stat(df, f"{label}{H}", xs, span, fit) for H in HORIZONS}
        for cut, (sub, m) in cuts.items():
            res[f"{cut}_{key}"] = stat(sub, f"{label}21", xs, span, fit, m)
    res["other_samples"] = {f"{a} to {b}": stat(df, f"{label}21", xs, (a, b), fit) for a, b in extra_spans}
    return {"id": sid, "sign": "positive", **res}


# ---- the signals ----

def d01(P, S, ev, df):
    """Abnormal returns around the last four announcements predict next month's return beyond ordinary momentum."""
    AR = np.nan_to_num(P["R"] - S)
    ear, mom = np.full(len(df), np.nan), np.full(len(df), np.nan)
    N = P["R"].shape[1]
    for t, g in df.groupby("t"):
        a, n = t - 251, g.n.to_numpy()
        e = ev[(ev.t >= a + 2) & (ev.t <= t - 2)]
        W = np.zeros((252, N), bool)
        for j in range(-2, 3):
            W[e.t + j - a, e.n] = True
        R = P["R"][a:t + 1]
        ok = (np.bincount(e.n, minlength=N) >= 3) & (np.isfinite(R).sum(0) >= 227)
        ear[g.index] = np.where(ok, np.where(W, AR[a:t + 1], 0).sum(0), np.nan)[n]
        mom[g.index] = np.where(ok, np.nansum(np.where(W[:231], 0, np.log1p(R[:231])), 0), np.nan)[n]
    df["ear12"], df["mom_ex"] = ear, mom
    df = df.dropna(subset=["ear12", "mom_ex"]).copy()
    df["score"], df["mom_r"] = k.xrank(df, "ear12", "t"), k.xrank(df, "mom_ex", "t")
    return evaluate("D01", df, ["score", "mom_r"])


def d02(P, df):
    """Last month's return continues when turnover was high and reverses when it was low."""
    stock = trailing21(P, df)
    df["z_ret"] = zscore(df, stock - peer_mean(df, stock))
    df["z_to"] = zscore(df, last21(P["V"], df).mean(0) / shares_known(df))
    df["score"] = df.z_ret * df.z_to
    span = ("2019-01-01", k.CONFIRM[1])
    q = k.between(df, span).groupby("t").score
    gap = (q.apply(lambda x: x[x >= x.quantile(0.9)].mean()) - q.apply(lambda x: x[x <= x.quantile(0.1)].mean())).mean()
    return evaluate("D02", df, ["score", "z_ret", "z_to"], primary=span, spread=gap,
                    extra_spans=[("2008-01-01", "2018-12-31"), ("2019-01-01", "2022-12-31")])


def d03(P, S, rf, me, df):
    """Momentum in market- and sector-hedged residuals predicts next-month sector-relative return."""
    c, stock, sector = monthly_returns(P, S, me)
    crf = np.cumsum(np.nan_to_num(rf))[me]
    bill = np.append(np.nan, np.diff(crf))[:, None]
    score, raw = np.full(len(df), np.nan), np.full(len(df), np.nan)
    row = {t: j for j, t in enumerate(me)}
    for t, g in df.groupby("t"):
        j, n = row[t], g.n.to_numpy()
        w = slice(j - 35, j + 1)
        e = residuals((stock[w] - bill[w])[:, n], (stock[w] - bill[w])[:, [P["spy"]]], (sector[w] - bill[w])[:, n])
        e = e[24:35]                                          # months t-12..t-2 of the fit window t-36..t-1
        score[g.index] = e.sum(0) / e.std(0, ddof=1)
        raw[g.index] = unbroken(P, me[j - 12], me[j - 1], n, (c[j - 1] / c[j - 12] - 1)[n])
    df["x"], df["raw"] = score, raw
    df = df.dropna(subset=["x", "raw"]).copy()
    df["score"], df["raw_r"] = k.xrank(df, "x", "t"), k.xrank(df, "raw", "t")
    res = evaluate("D03", df, ["score"], fit=rank_ic)
    res["slope_primary"], res["slope_confirm"] = (stat(df, "y21", ["score"], s) for s in (k.PRIMARY, k.CONFIRM))
    res["versus_raw_12_1"] = {}
    for key, span in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        sub = k.between(df, span)
        cmp = {"ic_residual": stat(df, "y21", ["score"], span, rank_ic), "ic_raw": stat(df, "y21", ["raw_r"], span, rank_ic)}
        ics = [rank_ic(sub, "y21", [x], MIN_STOCKS) for x in ("score", "raw_r")]
        cmp["ic_difference_t"] = round(k.nw_t(ics[0] - ics[1])[1], 2)
        for name, x in (("residual", "score"), ("raw", "raw_r")):
            ls = sub[sub[x] > 0.4].groupby("t").y21.mean() - sub[sub[x] < -0.4].groupby("t").y21.mean()
            cmp[f"worst_month_decile_spread_pct_{name}"] = round(100 * ls.min(), 2)
            cmp[f"worst_month_{name}"] = str(P["dates"][ls.idxmin()])
        res["versus_raw_12_1"][key] = cmp
    return res


def d04(P, S, me, df):
    """Reversal, sector momentum, same-month seasonality and low residual volatility, averaged without fitting."""
    stock = trailing21(P, df)
    _, ms, mk = monthly_returns(P, S, me)
    rel, row = ms - mk, {t: j for j, t in enumerate(me)}
    season = np.full(len(df), np.nan)
    for t, g in df.groupby("t"):
        past = [j for j in (row[t] + 1 - 12 * y for y in range(1, 11)) if j >= 1]
        x = rel[past][:, g.n.to_numpy()]
        cnt = np.isfinite(x).sum(0)
        season[g.index] = np.where(cnt >= 5, np.nansum(x, 0) / np.maximum(cnt, 1), np.nan)
    e = residuals(last21(P["R"], df), P["R"][df.t.to_numpy() - np.arange(20, -1, -1)[:, None], P["spy"]], last21(S, df))
    parts = {"reversal": peer_mean(df, stock) - stock, "sector_mom": stock.groupby([df.t, df.sec]).transform("mean"),
             "season": season, "low_vol": -e.std(0, ddof=3)}
    for name, x in parts.items():
        df[name] = zscore(df, x)
    df["x"] = df[list(parts)].mean(axis=1, skipna=False)
    df["score"] = k.xrank(df, "x", "t")
    span = ("2022-01-01", k.CONFIRM[1])
    res = evaluate("D04", df, ["score"], primary=span, label="r", extra_spans=[("2008-01-01", "2021-12-31")])
    res["parts_primary"] = {p: stat(df.assign(p=k.xrank(df, p, "t")), "r21", ["p"], span) for p in parts}
    res["hold_band"] = {f"{a} to {span[1]}": hold_band(P, k.between(df.dropna(subset=["x"]), (a, span[1])), me)
                        for a in ("2010-01-01", span[0])}
    return res


def hold_band(P, df, me):
    """Buy the top 10%, hold until a stock leaves the top 50%; excess over the equal-weight universe."""
    opens = pd.DataFrame(P["TRO"]).ffill(limit=5).to_numpy()
    nxt = dict(zip(me[:-1], me[1:]))
    N = opens.shape[1]
    held, drift, rows = np.zeros(N, bool), np.zeros(N), []
    for t, g in df.groupby("t"):
        if nxt.get(t, len(opens)) + 1 >= len(opens):
            break
        pct = np.zeros(N)
        pct[g.n] = g.x.rank(pct=True)
        held = (held & (pct > 0.5)) | (pct > 0.9)
        r = np.nan_to_num(unbroken(P, t + 1, nxt[t] + 1, slice(None), opens[nxt[t] + 1] / opens[t + 1] - 1))
        w = held / held.sum()
        gross = w @ r
        rows.append((gross - r[g.n].mean(), np.abs(w - drift).sum(), held.sum()))
        drift = w * (1 + r) / (1 + gross)
    x, traded, names = map(np.array, zip(*rows))
    out = {"months": len(x), "names_held": round(names.mean()), "traded_pct_of_book_per_month": round(100 * traded[1:].mean(), 1)}
    for bp in (0, 5, 10, 25):
        m, t, _ = k.nw_t(x - traded * bp / 1e4)
        out[f"excess_pct_per_year_at_{bp}bp"], out[f"t_at_{bp}bp"] = round(1200 * m, 2), round(t, 2)
    return out


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)


def compare(scaled, plain, months, w, draws=10_000):
    """Sharpe difference with a paired month-block bootstrap, and drawdowns at equal volatility."""
    d = pd.DataFrame({"m": months, "n": 1.0, "s": scaled, "s2": scaled ** 2, "p": plain, "p2": plain ** 2})
    M = d.groupby("m").sum().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(M), (draws, len(M)))
    n, s, s2, p, p2 = np.moveaxis(M[pick].sum(1), 1, 0)
    boot = np.sqrt(252) * (s / n / np.sqrt(s2 / n - (s / n) ** 2) - p / n / np.sqrt(p2 / n - (p / n) ** 2))
    diff = sharpe(scaled) - sharpe(plain)
    net = scaled - 5e-4 * np.abs(np.diff(w, prepend=w[0]))
    out = {"sharpe_scaled": sharpe(scaled), "sharpe_constant": sharpe(plain), "sharpe_diff": diff,
           "t": diff / boot.std(), "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
           "sharpe_diff_net_of_cost": sharpe(net) - sharpe(plain), "mean_exposure": w.mean()}
    for name, x in (("scaled", scaled), ("constant_equal_vol", plain * scaled.std() / plain.std())):
        path = np.cumprod(1 + x)
        out[f"max_drawdown_pct_{name}"] = 100 * (path / np.maximum.accumulate(np.append(1, path))[1:] - 1).min()
        out[f"worst_5_day_pct_{name}"] = 100 * pd.Series(np.log1p(x)).rolling(5).sum().pipe(np.expm1).min()
    out = {a: [round(v, 3) for v in b] if isinstance(b, list) else round(float(b), 3) for a, b in out.items()}
    return {**out, "days": len(scaled), "months": len(M)}


def bot_book(P, price, ev, hold=5):
    """Daily return of a long-only book: bot72 names after a positive SUE, open of d+2, `hold` sessions."""
    e = k.add_sue(ev)
    e = e[e.bot72 & (e.sue > 0) & (e.t + 1 + hold < len(P["dates"]))]
    e = e[price[e.t + 2, e.n] >= 5]
    total, count = np.zeros(len(P["dates"])), np.zeros(len(P["dates"]))
    for j in range(2, 2 + hold):
        t, n = e.t.to_numpy() + j, e.n.to_numpy()
        r = P["TRC"][t, n] / P["TRO"][t, n] - 1 if j == 2 else P["R"][t, n]
        np.add.at(total, t, np.nan_to_num(r))
        np.add.at(count, t, 1)
    return total, count


def m01(P, price, ev, rf):
    """Cutting exposure when recent volatility is high raises the Sharpe ratio and limits drawdowns."""
    spy, dates = P["R"][:, P["spy"]], pd.DatetimeIndex(P["dates"])
    sigma = pd.Series(spy).ewm(halflife=20).std().shift(1).to_numpy() * np.sqrt(252)
    w = np.minimum(1.5, 0.10 / sigma)
    total, count = bot_book(P, price, ev)
    book = np.where(count > 0, total / np.maximum(count, 1) - rf, 0.0)
    res = {"id": "M01", "sign": "positive"}
    for key, (a, b) in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        i = np.where((dates >= a) & (dates <= b))[0]
        months = dates[i].to_period("M")
        x = spy[i] - rf[i]
        res[f"spy_{key}"] = s = compare(w[i] * x, x, months, w[i])
        res[f"bot72_book_{key}"] = compare(w[i] * book[i], book[i], months, w[i])
        res[key] = {"coef_pct": s["sharpe_diff"], "t": round(s["t"], 2), "periods": s["months"], "n": s["days"]}
    p, c = res["primary"], res["confirm"]
    res["verdict"] = k.verdict("positive", (p["coef_pct"], p["t"], 0), (c["coef_pct"], c["t"], 0))
    if res["verdict"] == "PASS" and res["spy_primary"]["sharpe_diff_net_of_cost"] <= 0:
        res["verdict"] = "WEAK"
    return res


def show(r):
    print(f"\n{r['id']}  {r['name']}  ->  {r['verdict']}\n  unit: {r['unit']}")
    for key, v in r.items():
        if isinstance(v, dict) and "coef_pct" in v:
            print(f"  {key:24s} {v['coef_pct']!s:>8} t {v['t']!s:>6}  periods {v['periods']}  n {v['n']:,}")
        elif key not in ("id", "name", "sign", "verdict", "unit", "choices"):
            print(f"  {key}: {json.dumps(v, default=str)}")


def main():
    P, ev = k.load()
    cut_splices(P)
    sector = sector_map()
    price, S, rf, me = k.traded_open(P), k.sector_ex_self(P, sector), tbill(P), month_ends(P)
    code, sectors = k.sector_codes(P, sector)
    for unused in ("O", "H", "L"):
        del P[unused]
    start = int(np.searchsorted(P["dates"], np.datetime64("2008-01-01")))
    base = partial(cross_section, P, price, code, sectors.index("Technology"))
    monthly = base(me[me >= start])
    results = [d01(P, S, ev, base(np.arange(start, len(P["dates"]), 21))), d02(P, monthly.copy()),
               d03(P, S, rf, me, monthly.copy()), d04(P, S, me, monthly.copy()), m01(P, price, ev, rf)]
    names = {q["id"][:3]: q["name"] for q in json.loads((HERE.parent / "test_queue.json").read_text())}
    for r in results:
        r["name"], r["unit"], r["choices"] = names[r["id"]], UNITS[r["id"]], CHOICES[r["id"]]
        show(r)
    out = HERE.parent / "results" / "cross.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
