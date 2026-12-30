"""Shared estimator for the pre-registered signal tests. Rules live in ../PROTOCOL.md."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("SIGNAL_OUT_DIR", "."))
HORIZONS = (5, 10, 20, 60)
PRIMARY = ("2008-01-01", "2022-12-31")
CONFIRM = ("2023-01-01", "2026-11-30")
HURDLE = 2.8


def load():
    z = np.load(OUT / "panel.npz", allow_pickle=True)
    P = {k: z[k] for k in z.files}
    P["spy"] = int(np.where(P["symbols"] == "SPY")[0][0])
    trc = pd.DataFrame(P["TRC"])
    P["R"] = (trc / trc.shift(1) - 1).to_numpy()              # daily total return, close to close
    return P, pd.read_parquet(OUT / "events.parquet")


def event_beta(P, t, n, lo=250, hi=30, min_obs=120):
    """Market beta over sessions t-lo..t-hi, clipped to [0, 3]."""
    out = np.full(len(t), np.nan)
    m = P["R"][:, P["spy"]]
    for i, (a, b) in enumerate(zip(t, n)):
        if a - lo < 1:
            continue
        y, x = P["R"][a - lo:a - hi + 1, b], m[a - lo:a - hi + 1]
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() >= min_obs:
            out[i] = np.clip(np.cov(y[ok], x[ok])[0, 1] / x[ok].var(ddof=1), 0, 3)
    return out


def fwd(P, t, n, H, entry=2, beta=None):
    """Total return from the open of t+entry to the close of t+entry-1+H, minus beta x SPY."""
    T = len(P["dates"])
    a, z = t + entry, t + entry - 1 + H
    ok = z < T
    a_, z_ = np.where(ok, a, 0), np.where(ok, z, 0)
    r = P["TRC"][z_, n] / P["TRO"][a_, n] - 1
    s = P["TRC"][z_, P["spy"]] / P["TRO"][a_, P["spy"]] - 1
    y = r - (1.0 if beta is None else beta) * s
    y[~ok | ~np.isfinite(y)] = np.nan
    return y


def prior_rank(ev, col, days=91, min_n=30):
    """Percentile rank of col among announcements in the PRIOR `days` calendar days, in [-0.5, 0.5]."""
    d = ev.d.to_numpy("datetime64[D]").astype(int)
    x = ev[col].to_numpy(float)
    order = np.argsort(d, kind="stable")
    ds, xs = d[order], x[order]
    out = np.full(len(ev), np.nan)
    for k, i in enumerate(order):
        if not np.isfinite(x[i]):
            continue
        w = xs[np.searchsorted(ds, d[i] - days):np.searchsorted(ds, d[i])]
        w = w[np.isfinite(w)]
        if len(w) >= min_n:
            out[i] = (np.sum(w < x[i]) + 0.5 * np.sum(w == x[i])) / len(w) - 0.5
    return out


def xrank(df, col, by):
    """Cross-sectional percentile rank within each period, in [-0.5, 0.5]."""
    g = df.groupby(by)[col]
    return (g.rank() - 0.5) / g.transform("count") - 0.5


def nw_t(b, lags=4):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    T = len(b)
    if T < 8:
        return np.nan, np.nan, T
    e = b - b.mean()
    v = e @ e / T
    for L in range(1, min(lags, T - 1) + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / T
    return b.mean(), b.mean() / np.sqrt(v / T), T


def fama_macbeth(df, y, xs, period, min_n=100, winsor=(0.01, 0.99)):
    """Per-period OLS of y on [1, *xs]; returns a T x len(xs) frame of slopes."""
    rows = {}
    for p, g in df[[period, y, *xs]].dropna().groupby(period):
        if len(g) < min_n:
            continue
        v = g[y].clip(*g[y].quantile(list(winsor)))
        X = np.column_stack([np.ones(len(g)), g[xs].to_numpy(float)])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        rows[p] = np.linalg.lstsq(X, v.to_numpy(float), rcond=None)[0][1:]
    return pd.DataFrame.from_dict(rows, orient="index", columns=xs).sort_index()


def between(df, span, col="d"):
    return df[(df[col] >= span[0]) & (df[col] <= span[1])]


def verdict(sign, prim, conf, cost=0.0010):
    """prim / conf are (mean, t, n_periods) for the single primary coefficient."""
    s = 1 if sign == "positive" else -1
    agree = np.isfinite(conf[0]) and s * conf[0] > 0
    if s * prim[1] >= HURDLE and agree and s * prim[0] - cost > 0:
        return "PASS"
    if s * prim[1] >= 2.0 and agree:
        return "WEAK"
    return "FAIL"


# ---- shared features (all known by the close of session t+1, before entry) ----

def add_sue(ev):
    """Seasonal SUE: (EPS_q - EPS_q-4) / stdev(previous 8 seasonal changes, min 4). NaN if undefined."""
    ev = ev.sort_values(["symbol", "qe"]).copy()
    ev["sue"] = np.nan
    ev["dseas"] = np.nan
    for _, g in ev.groupby("symbol", sort=False):
        q, e = g.qe.to_numpy("datetime64[D]").astype(int), g.eps.to_numpy(float)
        ds = np.full(len(g), np.nan)
        for i in range(len(g)):
            j = np.where(np.abs(q - (q[i] - 365)) <= 20)[0]
            if len(j):
                ds[i] = e[i] - e[j[0]]
        s = np.full(len(g), np.nan)
        for i in range(len(g)):
            past = ds[max(0, i - 8):i]
            past = past[np.isfinite(past)]
            if len(past) >= 4 and np.isfinite(ds[i]):
                sd = past.std(ddof=1)
                if sd > 1e-4:
                    s[i] = ds[i] / sd
        ev.loc[g.index, "sue"], ev.loc[g.index, "dseas"] = s, ds
    return ev.sort_values(["t", "symbol"]).reset_index(drop=True)


def add_ear(P, ev):
    """Beta-adjusted return from the close of t-1 to the close of t+1 (the announcement reaction)."""
    t, n, T = ev.t.to_numpy(), ev.n.to_numpy(), len(P["dates"])
    ok = (t >= 1) & (t + 1 < T)
    a, z = np.where(ok, t - 1, 0), np.where(ok, t + 1, 0)
    x = P["TRC"][z, n] / P["TRC"][a, n] - 1 - ev.beta.to_numpy() * (P["TRC"][z, P["spy"]] / P["TRC"][a, P["spy"]] - 1)
    ev["ear"] = np.where(ok & np.isfinite(x), x, np.nan)
    return ev


def sector_codes(P, ev):
    s = ev.dropna(subset=["sector"]).drop_duplicates("symbol").set_index("symbol").sector
    names = sorted(s.unique())
    code = {k: i for i, k in enumerate(names)}
    return np.array([code.get(s.get(x), -1) for x in P["symbols"]]), names


def sector_ex_self(P, ev):
    """T x N daily return of each stock's sector (equal-weight universe members, excluding the stock)."""
    code, names = sector_codes(P, ev)
    R, out = np.where(np.abs(P["R"]) < 1.0, P["R"], np.nan), np.full(P["R"].shape, np.nan)
    M = P["member"] & np.isfinite(R)
    for c in range(len(names)):
        j = np.where(code == c)[0]
        r, m = np.where(M[:, j], R[:, j], 0.0), M[:, j]
        cnt = m.sum(1, keepdims=True) - m
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(cnt >= 5, (r.sum(1, keepdims=True) - r) / cnt, np.nan)
    return out


def event_frame(P, ev, start="2005-01-01"):
    """Universe events with beta, SUE, EAR, prior-91-day ranks, and beta-adjusted labels y5..y60."""
    ev = add_sue(ev)
    e = ev[ev.member & (ev.d >= start)].copy()
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["beta"] = event_beta(P, t, n)
    e = add_ear(P, e)
    price = P["C"][np.minimum(t + 1, len(P["dates"]) - 1), n]
    e = e[(price >= 5) & e.beta.notna().to_numpy()].copy()
    for H in HORIZONS:
        e[f"y{H}"] = fwd(P, e.t.to_numpy(), e.n.to_numpy(), H, beta=e.beta.to_numpy())
    e["sue_r"], e["ear_r"] = prior_rank(e, "sue"), prior_rank(e, "ear")
    e["q"] = e.d.dt.to_period("Q")
    return e


def report(df, y, xs, primary, sign, period="q", min_n=100, spans=(PRIMARY, CONFIRM)):
    """Run the primary regression in both samples; return a result dict with the verdict."""
    r = {}
    for name, span in zip(("primary", "confirm"), spans):
        b = fama_macbeth(between(df, span), y, xs, period, min_n)
        m, t, T = nw_t(b[primary]) if len(b) else (np.nan, np.nan, 0)
        r[name] = {"coef_pct": round(100 * m, 3), "t": round(t, 2), "periods": T,
                   "n": int(between(df, span)[[y, *xs]].dropna().shape[0])}
    r["sign"] = sign
    r["verdict"] = verdict(sign, *[(r[k]["coef_pct"] / 100, r[k]["t"], r[k]["periods"]) for k in ("primary", "confirm")])
    return r
