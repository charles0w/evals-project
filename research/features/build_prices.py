"""Price and calendar features, all known at the close of session s (tradable at the open of s+1).

Writes to b6/features:  prices.parquet, expected_report.parquet, market_days.parquet
Run:   python3 -I build_prices.py          Checks: python3 -I check_prices.py
Nothing here reads a price after the row's own session s.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(os.environ["SIGNAL_WORK"])
HF, OUT = S / "hfdata", S / "b6/features"
FED, FEDTEXT = S / "b6/data/fomc/data/meetings", S / "b6/data/fomctext/communications.csv"
DAY = np.timedelta64(1, "D")

# ---- repairs: panel series that are not the company's real prices (found by hand, see look*.py) ----
NOT_A_STOCK = ["RCIT"]                                   # an index level under a shell company's ticker
BAD_FROM = {"PARA": "2021-02-12",                        # price jumps to 101,500,000 with no volume
            "NHP": "2016-04-25",                         # mostly missing, then 1900 -> 0.24
            "MNST": "2026-07-20"}                        # flips between split and unsplit prices
BAD_DAY = {"PRG": "2021-04-06"}                          # 43.61 -> 26.01 -> 43.36
RESTART = {"CHRD": "2020-11-20", "WOLF": "2025-09-29",   # old shares cancelled in bankruptcy
           "BAK": "2005-05-16",                          # 2:1 split missing from the source
           "JCI": "2007-07-02"}                          # Tyco break-up missing from the source


# ---- exchange calendar: only closures that were scheduled, so it can be read ahead of time ----
def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    mo, dy = divmod(h + k - 7 * m + 114, 31)
    return np.datetime64(f"{y}-{mo:02d}-{dy + 1:02d}")


def nyse_holidays(years):
    out = []
    for y in years:
        nth = lambda mo, k, wd: np.busday_offset(f"{y}-{mo:02d}", k, roll="forward", weekmask=wd)
        out += [nth(1, 2, "Mon"), nth(2, 2, "Mon"), easter(y) - 2 * DAY, nth(9, 0, "Mon"), nth(11, 3, "Thu"),
                np.busday_offset(f"{y}-06", -1, roll="forward", weekmask="Mon")]
        for md in ["01-01", "07-04", "12-25"] + (["06-19"] if y >= 2022 else []):
            d = np.datetime64(f"{y}-{md}")
            wd = (d.astype(int) + 3) % 7                                     # Monday = 0
            if not (md == "01-01" and wd == 5):                              # a Saturday New Year is not observed
                out.append(d - DAY if wd == 5 else d + DAY if wd == 6 else d)
    return np.array(sorted(out), "datetime64[D]")


HOL = nyse_holidays(range(2003, 2029))
# Closures nobody could schedule; each was announced before the next open, so next_session may use them.
SPECIAL = np.array(["2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"], "datetime64[D]")


def next_session(d):
    return np.busday_offset(d, 1, holidays=np.r_[HOL, SPECIAL])


def sessions_between(a, b):
    """Scheduled sessions after day a, up to and including day b."""
    return np.busday_count(a + DAY, b + DAY, holidays=HOL)


# ---- panel ----
def clean_dividends(dv, sp):
    """Put every dividend on the same share count as the split-adjusted prices.

    The source forgot recent splits in some single rows: LRCX reads 2.00, 0.20, 2.00, 0.20 around its 10:1 split,
    which adds a false 5% to the return of each such day. Walking back from today, a row is divided by the later
    splits when that lands on one of the next four dividends and the printed amount matches none of them.
    This corrects units, not information: the cash amount was public on its own ex-date.
    """
    f = sp.split_factor.str.split(":", expand=True).astype(float)
    sp = sp.assign(f=f[0] / f[1], d=pd.to_datetime(sp.report_date))
    sp = sp[(sp.f >= 2) & (sp.d >= "2023-01-01")]
    dv = dv.sort_values(["symbol", "d"]).reset_index(drop=True).assign(paid=lambda t: t.amount, later=1.0)
    for s, g in sp.groupby("symbol"):
        i = dv.index[dv.symbol == s]
        a, t = dv.paid[i].to_numpy().copy(), dv.d[i].to_numpy()
        later = np.array([g.f[g.d > u].prod() for u in t])
        for k in range(len(a) - 2, -1, -1):
            near = lambda v: np.abs(np.log(v / a[k + 1:k + 5])).min()
            if later[k] > 1 and round(a[k], 2) == a[k] and near(a[k]) > 0.35 and near(a[k] / later[k]) < 0.3:
                a[k] /= later[k]
        dv.loc[i, "later"] = later
        if (a != dv.paid[i]).sum() >= 3:                 # one or two hits are more likely special dividends
            dv.loc[i, "paid"] = a
    dv.loc[dv.symbol == "NFE", "paid"] /= 50             # dividends carry the 2026 1:50 split, prices do not
    return dv


def read_raw(cut=None):
    """Raw panel and dividends; cut keeps only sessions 0..cut (used by the shift test)."""
    z = np.load(S / "bt/panel.npz", allow_pickle=True)
    P = {k: (z[k] if k == "symbols" else z[k][: None if cut is None else cut + 1]) for k in z.files}
    dv = pd.read_parquet(HF / "stock_dividend_events.parquet")
    dv = dv.assign(d=pd.to_datetime(dv.report_date), amount=dv.amount.astype(float))
    dv = dv[(dv.amount > 0) & dv.symbol.isin(P["symbols"]) & (dv.d >= "2004-01-01")]
    dv = clean_dividends(dv, pd.read_parquet(HF / "stock_split_events.parquet"))
    return P, dv[dv.d <= P["dates"][-1]]


def repair(P, dv):
    """Blank the bad series, mark breaks, and fix the dividends that the panel got wrong."""
    col = {s: i for i, s in enumerate(P["symbols"])}
    at = lambda d: int(np.searchsorted(P["dates"], np.datetime64(d, "D")))
    prices = {k: P[k].astype(float) for k in ("O", "C", "V", "TRO", "TRC")}
    for k, a in prices.items():
        for s in NOT_A_STOCK:
            a[:, col[s]] = np.nan
        for s, d in BAD_FROM.items():
            a[at(d):, col[s]] = np.nan
        for s, d in BAD_DAY.items():
            a[at(d):at(d) + 1, col[s]] = np.nan
        P[k] = a
    P["V"][P["V"] <= 0] = np.nan
    P["seg"] = np.zeros(P["C"].shape, np.int8)           # values never mix sessions from two segments
    for s, d in RESTART.items():
        P["seg"][at(d):, col[s]] = 1
    # The panel ignores any payout of 50%+ (KDP 2018 shows -82%), and adds some that the price was already
    # adjusted for (DHR 2016 shows +39%). Judge both by that day's own price drop.
    P["PX"] = P["C"].copy()                              # close, with payouts above 20% treated like a split
    for s, d, amt, paid, later in dv[["symbol", "d", "amount", "paid", "later"]].itertuples(index=False):
        k, i = at(d), col[s]
        if not 0 < k < len(P["dates"]) or P["dates"][k] != np.datetime64(d, "D"):
            continue
        prev, now = P["C"][k - 1, i], P["C"][k, i]
        big = paid / prev >= 0.2
        if (big or paid != amt) and np.isfinite(now / prev):
            if big:
                paid = next((v for v in (paid, paid / later) if now / prev < 1 - v / prev / 2), 0.0)
            right = (now + paid) / prev
            shown = P["TRC"][k, i] / P["TRC"][k - 1, i]
            P["TRC"][k:, i] *= right / shown
            P["TRO"][k:, i] *= right / shown
            if big:
                P["PX"][k:, i] *= (now + paid) / now
    R = np.full(P["C"].shape, np.nan)
    R[1:] = P["TRC"][1:] / P["TRC"][:-1] - 1
    R[1:][P["seg"][1:] != P["seg"][:-1]] = np.nan
    P["R"] = R
    return P


def mean_min(x, need):
    """Column mean, NaN when fewer than `need` values."""
    ok = np.isfinite(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok.sum(0) >= need, np.where(ok, x, 0).sum(0) / ok.sum(0), np.nan)


def minus_peers(x, sector):
    """x minus the plain average of the other members of the same sector (at least 5 of them)."""
    out = np.full(len(x), np.nan)
    for g in set(sector) - {""}:
        j = np.where((sector == g) & np.isfinite(x))[0]
        if len(j) >= 6:
            out[j] = x[j] - (x[j].sum() - x[j]) / (len(j) - 1)
    return out


def market_model(y, x, need):
    """Slope and residual standard deviation of each column of y on x."""
    ok = np.isfinite(y) & np.isfinite(x)[:, None]
    n = np.where(ok.sum(0) >= need, ok.sum(0), np.nan)
    X, Y = np.where(ok, x[:, None], 0), np.where(ok, y, 0)
    X, Y = np.where(ok, X - X.sum(0) / n, 0), np.where(ok, Y - Y.sum(0) / n, 0)
    b = (X * Y).sum(0) / (X * X).sum(0)
    return b, np.sqrt(((Y - b * X) ** 2).sum(0) / (n - 2))


# ---- prices.parquet ----
def build_prices(P, dv, only=None):
    """only = list of sessions to build (default: every week end and month end)."""
    D, sy, T = P["dates"], P["symbols"], len(P["dates"])
    spy = int(np.where(sy == "SPY")[0][0])
    month = D.astype("datetime64[M]").astype(int)
    week = (D.astype(int) + 3) // 7
    nx = next_session(D)
    month_end = nx.astype("datetime64[M]").astype(int) != month
    week_end = (nx.astype(int) + 3) // 7 != week
    pf = pd.read_parquet(HF / "stock_profile.parquet", columns=["symbol", "sector"]).drop_duplicates("symbol")
    sector = pd.Series(sy).map(pf.set_index("symbol").sector).fillna("").to_numpy(str)
    exdates = set(zip(dv.symbol, dv.d.to_numpy("datetime64[M]").astype(int)))

    # Calendar-month returns of every stock less the average member (2004 uses the members of 2005).
    me = np.where(month_end)[0]
    mret = np.full((len(me), len(sy)), np.nan)
    with np.errstate(invalid="ignore"):
        mret[1:] = np.where(P["seg"][me[1:]] == P["seg"][me[:-1]], P["TRC"][me[1:]] / P["TRC"][me[:-1]] - 1, np.nan)
    for k, s in enumerate(me):
        mem = P["member"][max(s, min(260, T - 1))]
        mret[k] -= np.nanmean(mret[k, mem]) if np.isfinite(mret[k, mem]).any() else np.nan
    pos = {month[s]: k for k, s in enumerate(me)}        # month number -> row of mret

    rows = []
    for s in np.where(month_end | week_end)[0] if only is None else only:
        j = np.where(P["member"][s] & np.isfinite(P["C"][s]))[0]
        if not len(j):
            continue

        def last(name, n):
            """The last n sessions up to s, without sessions from before a break."""
            a = slice(max(s - n + 1, 0), s + 1)
            return np.where(P["seg"][a][:, j] == P["seg"][s, j], P[name][a][:, j], np.nan)

        f = {}
        if month_end[s] and s >= 252:
            tr, tro, r, px = last("TRC", 253), last("TRO", 252), last("R", 252), last("PX", 252)
            m = P["R"][s - 251:s + 1, spy]
            night, day = tro / tr[:-1] - 1, tr[1:] / tro - 1
            both = np.isfinite(night) & np.isfinite(day)
            f["overnight_12m"] = mean_min(np.where(both, night, np.nan), 200)
            f["intraday_12m"] = mean_min(np.where(both, day, np.nan), 200)
            yrs = [pos[k] for k in (month[s] + 1 - 12 * y for y in range(1, 11)) if k in pos]
            f["same_month"] = mean_min(mret[yrs][:, j], 5) if yrs else np.full(len(j), np.nan)
            p = pos.get(month[s] - 1)
            f["reversal_1m"] = minus_peers(tr[-1] / tr[-1 - (s - me[p])] - 1, sector[j])
            top = -np.sort(-np.where(np.isfinite(r[-21:]), r[-21:], -np.inf), axis=0)[:5]
            f["max5"] = np.where(np.isfinite(r[-21:]).sum(0) >= 17, top.mean(0), np.nan)
            f["idio_vol_60d"] = market_model(r[-60:], m[-60:], 48)[1]
            f["beta_252d"] = market_model(r, m, 200)[0]
            enough = np.isfinite(px).sum(0) >= 200
            f["near_high"] = np.where(enough, px[-1] / np.nanmax(px, axis=0), np.nan)
            f["mom_12_1"] = tr[-22] / tr[0] - 1
            f["mom_6_1"] = tr[-22] / tr[-127] - 1
            avg = mean_min(px[-200:], 160)
            f["trend"] = np.where(np.isfinite(avg), px[-1] > avg, np.nan)
            dollars = last("C", 21) * last("V", 21) / 1e6
            f["illiquidity"] = mean_min(np.abs(r[-21:]) / dollars, 17)
            f["div_month"] = np.array([float(any((sy[i], month[s] + 1 - k) in exdates for k in (3, 6, 9, 12))) for i in j])
        if week_end[s] and s >= 50:
            tr, v = last("TRC", 6), last("V", 50)
            f["reversal_5d"] = minus_peers(tr[-1] / tr[0] - 1, sector[j])
            n = np.isfinite(v).sum(0)
            with np.errstate(invalid="ignore"):
                rank = (v < v[-1]).sum(0) + ((v == v[-1]).sum(0) + 1) / 2
            f["volume_shock"] = np.where((n >= 40) & np.isfinite(v[-1]), rank / np.maximum(n, 1), np.nan)
        if f:
            rows.append(pd.DataFrame({"n": j, "symbol": sy[j], "s": s, **f}))
    cols = ["overnight_12m", "intraday_12m", "same_month", "reversal_1m", "reversal_5d", "volume_shock", "max5",
            "idio_vol_60d", "beta_252d", "near_high", "mom_12_1", "mom_6_1", "trend", "illiquidity", "div_month"]
    out = pd.concat(rows, ignore_index=True).reindex(columns=["n", "symbol", "s", *cols])
    return out.dropna(subset=cols, how="all").reset_index(drop=True)


# ---- expected_report.parquet ----
def read_events(D):
    """Past releases from two tables. known = first session s at whose close the release was public.

    exact: SEC 8-K times (earnings_times.parquet, built by the eightk family), member quarters only, from 2005.
    older: bt/events.parquet, dates only, and before 2023 a guess (last 8-K before the 10-Q). It fills the gaps:
    foreign companies, and the year before a stock joined the top 1,000.
    """
    day = lambda v: v.to_numpy("datetime64[D]")
    a = pd.read_parquet(OUT / "earnings_times.parquet")
    a = pd.DataFrame({"n": a.n, "symbol": a.symbol, "q": day(a.period_end), "d": day(a.event_date), "known": a.s,
                      "after_close": (a.timing == "after").astype(float), "exact": True})
    b = pd.read_parquet(S / "bt/events.parquet")
    b = pd.DataFrame({"n": b.n, "symbol": b.symbol, "q": day(b.qe), "d": day(b.d), "known": np.searchsorted(D, day(b.d)),
                      "after_close": np.nan, "exact": False})
    return pd.concat([a, b], ignore_index=True)


def build_expected(P, ev, ahead=10):
    """Expected day = same weekday 52 weeks after last year's release of the same fiscal quarter.

    The row sits 10 scheduled sessions earlier, and is dropped when the quarter was already reported by then.
    typical_error = median size of the miss, in calendar days, over this stock's last 8 such forecasts.
    """
    D, rows, near = P["dates"], [], lambda u, v: np.abs((u - v).astype(int)) <= 20
    for (n, sym), g in ev.sort_values(["q", "exact"]).groupby(["n", "symbol"]):
        q, d, known, exact, late = (g[k].to_numpy() for k in ("q", "d", "known", "exact", "after_close"))
        q, d = q.astype("datetime64[D]"), d.astype("datetime64[D]")
        # One date per quarter: the exact one when there is one.
        use = np.array([exact[i] or not near(q[exact], q[i]).any() for i in range(len(g))])
        miss = np.full(len(g), np.nan)
        for j in np.where(use)[0]:
            ago = np.where(use & near(q + 365 * DAY, q[j]))[0]
            if len(ago):
                miss[j] = abs(int((d[j] - d[ago[-1]]).astype(int)) - 364)
        for i in np.where(use)[0]:
            due = np.busday_offset(d[i] + 364 * DAY, 0, roll="forward", holidays=HOL)
            start = np.busday_offset(due, -ahead, holidays=HOL)
            s = int(np.searchsorted(D, start, "right")) - 1                       # a session, or the one before a surprise closure
            if start > D[-1] or not P["member"][s, n] or not np.isfinite(P["C"][s, n]):
                continue
            if (near(q[i] + 365 * DAY, q) & (known <= s) & (exact | ~exact[i])).any():
                continue                                                          # this quarter is already out
            past = miss[use & (known <= s) & (q < q[i] + 345 * DAY) & np.isfinite(miss)][-8:]
            rows.append((n, sym, s, s + ahead, due, np.median(past) if len(past) >= 4 else np.nan, len(past), late[i], exact[i]))
    out = pd.DataFrame(rows, columns=["n", "symbol", "s", "expected_s", "expected_date", "typical_error", "n_past",
                                      "after_close", "exact_source"])
    return out.drop_duplicates(["n", "s"], keep="last").sort_values(["s", "n"]).reset_index(drop=True)


# ---- market_days.parquet ----
def fed_days():
    """Scheduled decision days. 2004-2006 come from the statement archive (all 24 were scheduled)."""
    m = pd.read_parquet(FED)
    a = m[m.scheduled].meeting_end_date.to_numpy("datetime64[D]")
    t = pd.read_csv(FEDTEXT, usecols=["Date", "Type"])
    b = t[(t.Type == "Statement") & t.Date.between("2004-01-01", "2006-12-31")].Date.to_numpy("datetime64[D]")
    return np.unique(np.r_[a, b])


# The source drops this meeting because it was called off on Sunday 15 March 2020. Until then it was scheduled.
CALLED_OFF, CALLED_OFF_ON = np.datetime64("2020-03-18"), np.datetime64("2020-03-15")


def build_market(P, fed):
    D, spy = P["dates"], int(np.where(P["symbols"] == "SPY")[0][0])
    c, r = pd.Series(P["C"][:, spy].astype(float)), pd.Series(P["R"][:, spy])
    nx, month = next_session(D), D.astype("datetime64[M]")
    due = fed[np.searchsorted(fed, D, "right")]
    due = np.where((nx <= CALLED_OFF_ON) & (D < CALLED_OFF) & (due > CALLED_OFF), CALLED_OFF, due)
    weekday_after = np.busday_offset(nx, 1)                                       # next Monday-to-Friday day after s+1
    avg = c.rolling(200).mean()
    return pd.DataFrame({
        "s": np.arange(len(D)), "date": D,
        "fed_sessions": sessions_between(D, due),                                 # 1 = decision on s+1
        "fed_days": (due - D).astype(int),
        "month_day": pd.Series(D).groupby(month).cumcount().to_numpy() + 1,       # 1 = first session of the month
        "month_left": sessions_between(D, (month + np.timedelta64(1, "M")).astype("datetime64[D]") - DAY),   # 0 = last session
        "weekday": (D.astype(int) + 3) % 7,                                       # 0 = Monday
        "before_holiday": np.isin(weekday_after, HOL).astype(int),                # about s+1
        "spy_trend": np.where(avg.notna(), c > avg, np.nan),
        "spy_vol21": r.rolling(21).std() * np.sqrt(252)})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P, dv = read_raw()
    P = repair(P, dv)
    for name, df in [("market_days", build_market(P, fed_days())), ("expected_report", build_expected(P, read_events(P["dates"]))),
                     ("prices", build_prices(P, dv))]:
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        print(name, df.shape, flush=True)


if __name__ == "__main__":
    main()
