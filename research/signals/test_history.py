"""Signals that use a firm's own history or its later-reporting peers: E05, E06, N03, N04.

Rules: ../PROTOCOL.md. Definitions: ../test_queue.json. CHOICES were written before any result was seen,
except entries marked CORRECTED. Those replaced a less literal reading after an independent rebuild
disagreed on E05 and N03. Each was ruled on from the wording alone, and no verdict changed. FIRST_RUN
keeps the original numbers.
Run: SIGNAL_DATA_DIR=... SIGNAL_OUT_DIR=... python test_history.py
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV

import core as k
from core import traded_open

DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
RESULTS = Path(__file__).resolve().parent.parent / "results"
SPANS = {"primary": k.PRIMARY, "confirm": k.CONFIRM}
MIN_SUBSET = 20            # events per quarter for the bot72 subset (descriptive only)
LAGS = [f"s{j}" for j in range(12)]

FIRST_RUN = {                # coef_pct, t: before the CORRECTED readings
    "E05": {"primary": (-2.040, -1.72), "confirm": (-1.090, -0.57)},
    "E06": {"primary": (0.035, 0.18), "confirm": (-0.188, -0.66)},
    "N03": {"primary": (-0.296, -0.61), "confirm": (0.618, 0.96)},
    "N04": {"primary": (-0.284, -0.99), "confirm": (-0.034, -0.11)},
}
COMMON = [
    "CORRECTED: the $5 floor uses the entry open as it traded, with later splits undone (PROTOCOL.md: 'price at least "
    "$5 at entry'). the first version of core.event_frame used the close of d+1 adjusted for future splits, which is look-ahead.",
    "CORRECTED: the SUE rank uses every quarter with EPS on file (E01: 'previous 8 seasonal changes'). core.event_frame "
    "sees only quarters whose announcement date is known.",
    "CORRECTED: d is the session the announcement rolls to, and an announcement without a beta still counts in the "
    "prior-91-day windows.",
    "EPS of exactly 0.00 is treated as missing: 168 member events for quarters ending September to "
    "November 2026 carry a zero placeholder, which would otherwise create false SUEs in CONFIRM. Older zeros are mostly "
    "gaps too: 3,044 of 3,607 for these symbols sit next to another zero.",
    "Bot72 and ex-Technology cuts keep ranks computed on the full universe and only drop events from the "
    "regression. Bot72 quarters need 20 events instead of 100.",
]
CHOICES = {
    "E05": [
        "Lagged SUEs use the full quarterly EPS file with core.add_sue, so quarters without a dated announcement "
        "still count. All of them were reported before quarter q was announced.",
        "An event needs all 12 SUEs. Nothing is imputed.",
        "Each SUE lag is percentile-ranked against announcements in the prior 91 days (core.prior_rank).",
        "First refit is for 2008, trained on announcements since July 2005. A training label must end at least 20 "
        "sessions before the first session of the test year.",
        "Elastic net with l1_ratio fixed at 0.5. The penalty minimises squared error over 4 forward-chained folds "
        "inside the training window, with the same purge and embargo.",
        "If the chosen penalty sets every coefficient to zero, the Score is constant and its rank IC counts as 0.",
        "The spec does not fix the folds. The rebuild used 5 equal-time folds, and on its sample the 2020 refit kept some "
        "lags for a 0.004% gain in cross-validated error, which moved PRIMARY to -2.527 (t -2.79). On this sample both "
        "layouts choose the empty model in every year. FAIL either way.",
        "SUE_q alone is its prior-91-day rank, as in E01 but from the full EPS file. Both ICs use the "
        "same events, quarter by quarter.",
        "coef_pct is the rank IC difference times 100. The 10 bp cost test uses the top-minus-bottom return "
        "spread of the Score.",
    ],
    "E06": [
        "d_i+1 to d_i+5 are trading sessions. CORRECTED: peers are universe events with the same industry label and no "
        "price floor, because the floor is an entry rule. The very first run applied a d+6 price filter to peers, which "
        "looks ahead by up to 5 sessions; that gave 0.067 (t 0.34).",
        "CORRECTED: EAR uses price closes, as E02 defines it. core.add_ear includes dividends.",
        "A peer with the same quarter end and the same EPS is the firm's other share class, so it counts as self.",
        "The stdev of PeerEAR comes from announcements in the prior 91 days, not the full quarter.",
        "The Score is then percentile-ranked against the prior 91 days, because the protocol ranks every "
        "score that is not a flag.",
        "Industry return: equal-weight total return of the industry's other members, close d_i to close d_i+6, "
        "in raw units, winsorized at 1%/99% within quarter, not multiplied by sign(EAR_i), as the spec words it. "
        "The version multiplied by sign(EAR_i) is reported as descriptive.",
        "Label horizons all start at the open of d_i+7. CORRECTED: so does the $5 floor.",
    ],
    "N03": [
        "rho_i is the textbook lag-1 autocorrelation (demeaned, divided by the full sum of squares) of seasonal "
        "EPS changes in quarters q-16 to q-1, with at least 12 of them present, from the full EPS file.",
        "Sector mean rho is the mean over same-sector announcements in the prior 91 days, at least 10.",
        "CORRECTED: the Score, a product of two centred ranks, is itself percentile-ranked against the prior 91 days. "
        "PROTOCOL.md ranks every score that is not a flag. The unranked product is reported as descriptive; its "
        "coefficient is in different units (SUE spread at the highest rho* minus the spread at the lowest).",
    ],
    "N04": [
        "CORRECTED: EAR uses price closes, as E02 defines it. core.add_ear includes dividends.",
        "Scaling stdev uses daily total returns over the 60 sessions that end the day before each print, "
        "at least 40 of them.",
        "All three previous announcements must have an EAR and fall within 300 sessions.",
        "The Score is percentile-ranked against the prior 91 days (protocol rule for any score that is not a "
        "flag). The raw 1%/99%-winsorized version is reported as descriptive.",
        "|NOW| and momentum enter in raw units, winsorized at 1%/99% within quarter. SUE rank and momentum are "
        "not multiplied by sign(NOW), as the spec words it. The signed version is reported as descriptive.",
        "12-1 momentum compounds daily total returns over sessions d-252 to d-21, leaving out sessions d and d+1 "
        "of every announcement, with at least 200 daily returns.",
    ],
}


# ---- events ----

def universe(P, ev, hist):
    """Every universe event with SUE from the full EPS file, beta and EAR. No price floor yet."""
    e = ev[ev.member & (ev.d >= "2005-01-01")].reset_index(drop=True)
    e["sue"] = lagged(*hist, e, "sue", [0])[:, 0]
    e["beta"] = k.event_beta(P, e.t.to_numpy(), e.n.to_numpy())
    e["q"] = e.d.dt.to_period("Q")
    return k.add_ear(price_only(P), e)


def tradable(P, e, entry=2):
    """Events priced at least $5, as traded, at the open of session t+entry."""
    e = e[e.t + entry < len(P["dates"])]
    return e[P["traded_open"][e.t + entry, e.n] >= 5].reset_index(drop=True)


def price_only(P):
    """P with price closes in place of the total-return index."""
    return {**P, "TRC": P["C"].astype(float)}


# ---- history and peer features ----

def eps_history(ev):
    """Seasonal EPS change and SUE on a firm x fiscal-quarter grid, from the full EPS file."""
    h = pd.read_parquet(DATA / "stock_tailing_eps.parquet", columns=["symbol", "report_date", "eps"])
    h = h[h.symbol.isin(ev.symbol.unique())].rename(columns={"report_date": "qe"})
    h["qe"], h["t"] = pd.to_datetime(h.qe), 0
    h["eps"] = h.eps.where(h.eps != 0)
    h = k.add_sue(h)
    first = h.groupby("symbol").qe.min()
    h["k"] = quarter_index(h, first)
    h = h.sort_values("qe").drop_duplicates(["symbol", "k"], keep="last")
    row = {s: i for i, s in enumerate(first.index)}
    grid = {c: np.full((len(row), h.k.max() + 1), np.nan) for c in ("dseas", "sue")}
    for c in grid:
        grid[c][h.symbol.map(row), h.k] = h[c]
    return grid, row, first


def quarter_index(df, first):
    return ((df.qe - df.symbol.map(first)).dt.days / 91.3125).round().astype(int)


def lagged(grid, row, first, e, col, lags):
    """events x len(lags) matrix of `col` at fiscal quarters q - lag."""
    i, q = e.symbol.map(row).to_numpy(), quarter_index(e, first).to_numpy()
    return np.column_stack([np.where(q >= j, grid[col][i, np.maximum(q - j, 0)], np.nan) for j in lags])


def lag1_autocorr(X, min_n=12):
    """Row-wise lag-1 autocorrelation of X (time runs left to right), skipping missing quarters."""
    cnt = np.isfinite(X).sum(1)
    D = X - (np.nansum(X, axis=1) / np.maximum(cnt, 1))[:, None]
    num, den = np.nansum(D[:, 1:] * D[:, :-1], axis=1), np.nansum(D ** 2, axis=1)
    ok = (cnt >= min_n) & (den > 0)
    return np.where(ok, num / np.where(ok, den, 1), np.nan)


def trailing(df, col, stat, min_n, days=91):
    """stat of col over announcements in the prior `days` calendar days, excluding the same day."""
    d, x = df.d.to_numpy("datetime64[D]").astype(int), df[col].to_numpy(float)
    order = np.argsort(d, kind="stable")
    ds, xs, out = d[order], x[order], np.full(len(df), np.nan)
    for day in np.unique(d):
        w = xs[np.searchsorted(ds, day - days):np.searchsorted(ds, day)]
        w = w[np.isfinite(w)]
        if len(w) >= min_n:
            out[d == day] = stat(w)
    return out


def later_peer_ear(e):
    """Mean EAR of same-industry firms announcing in sessions t+1..t+5, at least 2."""
    out = pd.Series(np.nan, index=e.index)
    for _, g in e[e.ear.notna()].groupby("industry"):
        g = g.sort_values("t")
        t, n, ear, eps, qe = (g[c].to_numpy() for c in ("t", "n", "ear", "eps", "qe"))
        res = np.full(len(g), np.nan)
        for i in range(len(g)):
            j = slice(np.searchsorted(t, t[i], "right"), np.searchsorted(t, t[i] + 5, "right"))
            peer = (n[j] != n[i]) & ~((qe[j] == qe[i]) & (eps[j] == eps[i]))
            if peer.sum() >= 2:
                res[i] = ear[j][peer].mean()
        out[g.index] = res
    return out


def industry_return(P, ev, e, days=6):
    """Equal-weight return of the industry's other universe members, close of t to close of t+days."""
    ind = ev.dropna(subset=["industry"]).drop_duplicates("symbol").set_index("symbol").industry
    label = np.array([ind.get(s, "") for s in P["symbols"]])
    members = {c: np.where(label == c)[0] for c in np.unique(label) if c}
    out = np.full(len(e), np.nan)
    for i, (t, n, c) in enumerate(zip(e.t, e.n, e.industry)):
        if t + days >= len(P["dates"]) or c not in members:
            continue
        j = members[c]
        j = j[(j != n) & P["member"][t, j]]
        r = P["TRC"][t + days, j] / P["TRC"][t, j] - 1
        r = r[np.isfinite(r)]
        if len(r) >= 2:
            out[i] = r.mean()
    return out


def scaled_reactions(P, ev):
    """EAR / 60-day daily stdev before the print, for every announcement, and the sum of the previous three."""
    a = ev.sort_values(["symbol", "t"]).copy()
    a["beta"] = k.event_beta(P, a.t.to_numpy(), a.n.to_numpy())
    a = k.add_ear(price_only(P), a)
    sd = np.full(len(a), np.nan)
    for i, (t, n) in enumerate(zip(a.t, a.n)):
        r = P["R"][max(t - 60, 1):t, n]
        r = r[np.isfinite(r)]
        if len(r) >= 40:
            sd[i] = r.std(ddof=1)
    a["z"] = a.ear / np.where(sd > 0, sd, np.nan)
    g = a.groupby("symbol")
    past = g.z.shift(1) + g.z.shift(2) + g.z.shift(3)
    a["past3"] = past.where(a.t - g.t.shift(3) <= 300)
    return a[["symbol", "qe", "z", "past3"]]


def momentum_ex_prints(P, ev, e):
    """Total return over sessions t-252..t-21, leaving out sessions t and t+1 of every announcement."""
    R = P["R"].copy()
    for lag in (0, 1):
        ok = ev.t + lag < len(R)
        R[ev.t[ok] + lag, ev.n[ok]] = np.nan
    cum, cnt = np.cumsum(np.nan_to_num(np.log1p(R)), axis=0), np.cumsum(np.isfinite(R), axis=0)
    t, n = e.t.to_numpy(), e.n.to_numpy()
    ok = t >= 253
    hi, lo = np.where(ok, t - 21, 0), np.where(ok, t - 253, 0)
    enough = ok & (cnt[hi, n] - cnt[lo, n] >= 200)
    return np.where(enough, np.exp(cum[hi, n] - cum[lo, n]) - 1, np.nan)


def winsorize(df, col):
    g = df.groupby("q")[col]
    return df[col].clip(g.transform("quantile", 0.01), g.transform("quantile", 0.99))


# ---- evaluation ----

def cuts(df):
    """The two standard subsets, each with its minimum number of events per quarter."""
    return {"bot72": (df[df.bot72], MIN_SUBSET), "ex_technology": (df[df.sector != "Technology"], 100)}


def evaluate(name, sign, df, label, H, xs, primary, secondary=None):
    """Primary regression, every horizon, and the two standard cuts."""
    def stats(d, h, regressors, min_n=100):
        r = k.report(d, f"{label}{h}", regressors, primary, sign, min_n=min_n)
        return {s: r[s] for s in SPANS}
    main = k.report(df, f"{label}{H}", xs, primary, sign)
    c = cuts(df)
    return {"name": name, "sign": sign, "horizon": H, "primary": main["primary"], "confirm": main["confirm"],
            "verdict": main["verdict"],
            "horizons": {h: stats(df, h, xs) for h in k.HORIZONS},
            "bot72": stats(c["bot72"][0], H, xs, MIN_SUBSET),
            "ex_technology": stats(c["ex_technology"][0], H, xs),
            "secondary": {key: stats(d, H, regs) for key, (d, regs) in (secondary or {}).items()}}


# ---- E05 ----

def walk_forward(P, e):
    """Out-of-sample elastic-net score per event, refit each calendar year from 2008."""
    gap = 21 + 20                                  # label ends at t+21, then a 20-session embargo
    d = e.dropna(subset=LAGS).sort_values("t")
    first = {y: int(np.searchsorted(P["dates"], np.datetime64(f"{y}-01-01"))) for y in range(2008, 2027)}
    score, fits = pd.Series(np.nan, index=e.index), {}
    for y, t0 in first.items():
        tr = d[(d.t + gap < t0) & d.y20.notna()]
        te = d[d.d.dt.year == y]
        lab = tr.groupby("q").y20
        target = tr.y20.clip(lab.transform("quantile", 0.01), lab.transform("quantile", 0.99)).to_numpy()
        t, X = tr.t.to_numpy(), tr[LAGS].to_numpy()
        blocks = np.array_split(np.arange(len(tr)), 5)
        folds = [(np.where(t + gap < t[b[0]])[0], b) for b in blocks[1:]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = ElasticNetCV(l1_ratio=0.5, alphas=50, cv=folds).fit(X, target)
        score[te.index] = m.predict(te[LAGS].to_numpy())
        fits[y] = {"n_train": len(tr), "alpha": float(m.alpha_), "coef_pct": [round(100 * c, 3) for c in m.coef_]}
    return score, fits


def same_sign_streak(S):
    """Signed length of the current run of same-sign SUEs (column 0 is the latest quarter)."""
    sign = np.sign(S)
    run = np.cumprod(sign == sign[:, :1], axis=1).sum(1)
    return np.where(np.isfinite(S).all(1), run * sign[:, 0], np.nan)


def quarterly_ic(df, y, col, min_n):
    def ic(g):
        return 0.0 if np.ptp(g[col]) < 1e-12 else g[col].corr(g[y], method="spearman")     # constant score
    d = df[["q", y, col]]
    return d.groupby("q")[[y, col]].apply(lambda g: ic(g) if len(g) >= min_n else np.nan).dropna()


def ic_stats(df, y, a, b=None, min_n=100):
    """Mean quarterly rank IC of a (minus that of b), times 100, per sample."""
    out = {}
    for s, span in SPANS.items():
        d = k.between(df, span).dropna(subset=[y, "score", "s0", "streak"])
        x = quarterly_ic(d, y, a, min_n)
        if b:
            x = x - quarterly_ic(d, y, b, min_n)
        m, t, T = k.nw_t(x) if x.std() > 0 else (x.mean(), np.nan, len(x))     # constant: t undefined
        out[s] = {"coef_pct": round(100 * m, 3), "t": round(t, 2), "periods": T, "n": len(d)}
    return out


def e05_sue_history(P, ev, u, e, hist):
    """A regularised combination of the last 12 SUEs ranks y_20 better than the latest SUE alone."""
    df = e.copy()
    S = lagged(*hist, df, "sue", range(12))
    df["streak"] = same_sign_streak(S)
    for j, c in enumerate(LAGS):
        df[c] = S[:, j]
        df[c] = k.prior_rank(df, c)
    df["score"], fits = walk_forward(P, df)
    df["score_rank"] = k.xrank(df, "score", "q")
    main = ic_stats(df, "y20", "score", "s0")
    spread = k.report(df, "y20", ["score_rank"], "score_rank", "positive")
    v = k.verdict("positive", *[(main[s]["coef_pct"], main[s]["t"], main[s]["periods"]) for s in SPANS], cost=0)
    if v == "PASS" and spread["primary"]["coef_pct"] <= 0.10:
        v = "WEAK"
    c = cuts(df)
    return {"name": "Multi-quarter SUE history", "sign": "positive", "horizon": 20, **main, "verdict": v,
            "horizons": {h: ic_stats(df, f"y{h}", "score", "s0") for h in k.HORIZONS},
            "bot72": ic_stats(c["bot72"][0], "y20", "score", "s0", MIN_SUBSET),
            "ex_technology": ic_stats(c["ex_technology"][0], "y20", "score", "s0"),
            "secondary": {"ic_score": ic_stats(df, "y20", "score"), "ic_sue_q": ic_stats(df, "y20", "s0"),
                          "ic_score_minus_streak": ic_stats(df, "y20", "score", "streak"),
                          "return_spread_score": {s: spread[s] for s in SPANS}},
            "fits": fits}


# ---- E06, N03, N04 ----

def e06_later_peers(P, ev, u, e, hist):
    """When same-industry firms that report later react the way firm i did, firm i's drift continues."""
    df = tradable(P, u.assign(peer=later_peer_ear(u)), entry=7)
    side = np.sign(df.ear)
    df["raw"] = side * df.peer / trailing(df, "peer", lambda w: w.std(ddof=1), 30)
    df["score"] = k.prior_rank(df, "raw")
    df["ind_ret"] = industry_return(P, ev, df)
    df["ind_ret"] = winsorize(df, "ind_ret")
    df["ind_ret_signed"] = side * df.ind_ret
    for h in k.HORIZONS:
        df[f"z{h}"] = side * k.fwd(P, df.t.to_numpy(), df.n.to_numpy(), h, entry=7, beta=df.beta.to_numpy())
    return evaluate("Confirmation by peers that report after the firm", "positive", df, "z", 10,
                    ["score", "ind_ret"], "score",
                    {"signed_industry_control": (df, ["score", "ind_ret_signed"]),
                     "no_control": (df, ["score"]),
                     "raw_score_per_stdev": (df.assign(score=winsorize(df, "raw")), ["score", "ind_ret"])})


def n03_sue_x_persistence(P, ev, u, e, hist):
    """SUE predicts drift only where the firm's own earnings changes are persistent."""
    df = e.copy()
    df["rho"] = lag1_autocorr(lagged(*hist, df, "dseas", range(16, 0, -1)))
    print("N03 diagnostic, mean rho by year:", df.groupby(df.d.dt.year).rho.mean().round(3).to_dict())
    sector = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("sector"):
        sector[g.index] = trailing(g, "rho", np.mean, 10)
    df["rho_star"] = 0.5 * df.rho + 0.5 * sector
    df["rho_r"] = k.prior_rank(df, "rho_star")
    df["raw"] = df.sue_r * df.rho_r
    df["score"] = k.prior_rank(df, "raw")
    xs = ["score", "sue_r", "rho_r"]
    r = evaluate("SUE scaled by the firm's own surprise persistence", "positive", df, "y", 20, xs, "score",
                 {"unranked_product": (df.assign(score=df.raw), xs)})
    r["rho_by_year"] = df.groupby(df.d.dt.year).rho.mean().round(4).to_dict()
    return r


def n04_reaction_streak(P, ev, u, e, hist):
    """A reaction in the direction of the previous three announcement reactions continues."""
    df = e.merge(scaled_reactions(P, ev), on=["symbol", "qe"], how="left", validate="one_to_one")
    side = np.sign(df.z)
    df["raw"] = side * df.past3
    df["score"] = k.prior_rank(df, "raw")
    df["abs_now"], df["mom"] = df.z.abs(), momentum_ex_prints(P, ev, df)
    df["abs_now"], df["mom"] = winsorize(df, "abs_now"), winsorize(df, "mom")
    df["sue_signed"], df["mom_signed"] = side * df.sue_r, side * df.mom
    for h in k.HORIZONS:
        df[f"z{h}"] = side * df[f"y{h}"]
    controls = ["abs_now", "sue_r", "mom"]
    return evaluate("Current reaction confirmed by the previous three", "positive", df, "z", 20,
                    ["score", *controls], "score",
                    {"signed_controls": (df, ["score", "abs_now", "sue_signed", "mom_signed"]),
                     "no_control": (df, ["score"]),
                     "raw_score_winsorized": (df.assign(score=winsorize(df, "raw")), ["score", *controls])})


def show(sid, r):
    def line(tag, s):
        a, b = s["primary"], s["confirm"]
        print(f"{sid:4s} {tag:26s} {a['coef_pct']:8.3f} {a['t']:6.2f} {a['periods']:3d} {a['n']:6d}  | "
              f"{b['coef_pct']:8.3f} {b['t']:6.2f} {b['periods']:3d} {b['n']:6d}")
    line(f"PRIMARY H={r['horizon']} {r['verdict']}", r)
    for h, s in r["horizons"].items():
        line(f"H={h}", s)
    for tag in ("bot72", "ex_technology"):
        line(tag, r[tag])
    for tag, s in r["secondary"].items():
        line(tag, s)


def jsonable(x):
    """Same structure with plain Python numbers and None in place of NaN."""
    if isinstance(x, dict):
        return {str(a): jsonable(b) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(b) for b in x]
    x = x.item() if isinstance(x, np.generic) else x
    return None if isinstance(x, float) and not np.isfinite(x) else x


def main():
    P, ev = k.load()
    P["traded_open"] = traded_open(P)
    ev["eps"], ev["d"] = ev.eps.where(ev.eps != 0), pd.to_datetime(P["dates"][ev.t])
    hist = eps_history(ev)
    u = universe(P, ev, hist)
    e = tradable(P, u)
    e["sue_r"] = k.prior_rank(e, "sue")
    for h in k.HORIZONS:
        e[f"y{h}"] = k.fwd(P, e.t.to_numpy(), e.n.to_numpy(), h, beta=e.beta.to_numpy())
    tests = {"E05": e05_sue_history, "E06": e06_later_peers, "N03": n03_sue_x_persistence, "N04": n04_reaction_streak}
    out = {}
    for sid, test in tests.items():
        out[sid] = {"id": sid, **test(P, ev, u, e, hist), "first_run": FIRST_RUN[sid],
                    "interpretation_choices": CHOICES[sid] + COMMON}
    print(f"{'':31s} {'coef%':>8s} {'t':>6s} {'T':>3s} {'n':>6s}  | {'coef%':>8s} {'t':>6s} {'T':>3s} {'n':>6s}")
    for sid, r in out.items():
        show(sid, r)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "history.json").write_text(json.dumps(jsonable(out), indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
