"""Insider trades (SEC Form 4) -> b6/features/insider.parquet. Run the four steps in this order:

    python3 -I build_insider.py trades        raw Form 4 rows -> trades.parquet
    python3 -I build_insider.py fingerprint   which CIK trades at which panel symbol's prices
    python3 -I build_insider.py companies     -> companies.parquet (n, CIK, from, to) and scale.parquet
    python3 -I build_insider.py features      -> features/insider.parquet

Row (n, s): EDGAR accepted the filing by 08:55 New York on session s+1, so it can be traded at the open of s+1.
Uses no price later than the trade it checks. Share counts and market value use the close of s.
"""
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(os.environ["SIGNAL_WORK"])
RAW = ROOT / "b6/data/insider/data"
HF = ROOT / "hfdata"
WORK = ROOT / "b6/work/insider"
OUT = ROOT / "b6/features/insider.parquet"


def db():
    c = duckdb.connect()
    c.execute(f"set threads=1; set memory_limit='2GB'; set temp_directory='{WORK}/tmp'; set timezone='America/New_York'")
    return c


def panel(*keys):
    z = np.load(ROOT / "bt/panel.npz", allow_pickle=True)
    return [z[k].astype(str) if k == "symbols" else z[k] for k in keys]


# ------------------------------------------------------------------ 1. trades
CEO_CFO = r"\bc\.?\s?e\.?\s?o\b|\bc\.?f\.?o\b|chief\s+exec|chief\s+fin"
NOT_CEO_CFO = r"former|retired|subsid|divis|\bunit\b|group chief|assistant"
# A fund or parent company that ticks the "director" box holds no office itself (GE selling Baker Hughes, PIF buying Lucid).
ENTITY = (r"\b(llc|l\.l\.c|lp|l\.p|llp|inc|corp|corporation|company|ltd|limited|plc|funds?|partners|partnership|holdings|capital|"
          r"group|trust|foundation|associates|investments?|investors|management|ventures?|advisors|equity|gmbh|estate of|pension|board)\b"
          r"|\b(co|sa|ag|nv|bv|bank)\.?(\s*/.*)?$|s\.a\.|n\.v\.|\bl l c$")


def trades():
    """Open-market buys and sales by officers and directors, one row per trade line, as filed.

    Skipped: derivatives, swaps, rows of a 4/A that only repeat or correct a trade already public
    ('unchanged', 'amended' with a P/S parent) and 4/A rows the source could not link ('unresolved') when the same
    person already reported a trade with that date or that number of shares.
    A joint filing is ONE decision: its first-listed person who is officer or director stands for it.
    """
    c = db()
    c.execute(f"""create table t as
      select transaction_id, accession_number acc, form_type, knowledge_date at time zone 'America/New_York' public_et,
             issuer_cik cik, ticker, security_title, case when transaction_date >= date '1990-01-01' then transaction_date::timestamp end tdate, transaction_code code, shares, price,
             shares_owned_after owned, ownership_type own, amendment_status, supersedes_transaction_id parent,
             coalesce(is_10b5_1, false) or coalesce(filing_aff10b5_one, false)
               or regexp_matches(coalesce(footnote_text, ''), '10b-?5', 'i') plan
      from read_parquet('{RAW}/transactions/*/*/*.parquet', hive_partitioning=false)
      where not is_derivative and transaction_code in ('P', 'S') and not coalesce(equity_swap_involved, false)
        and coalesce(acquired_disposed, '') <> case when transaction_code = 'P' then 'D' else 'A' end""")
    c.execute(f"""create table o as
      select accession_number acc, arg_min(reporting_owner_cik, reporting_owner_index) insider,
             arg_min(reporting_owner_name, reporting_owner_index) insider_name,
             bool_or(regexp_matches(coalesce(officer_title, ''), '{CEO_CFO}', 'i')
                     and not regexp_matches(officer_title, '{NOT_CEO_CFO}', 'i')) ceo_cfo
      from read_parquet('{RAW}/owners/*/*/*.parquet', hive_partitioning=false)
      where (is_officer or is_director) and not regexp_matches(coalesce(reporting_owner_name, ''), '{ENTITY}', 'i')
        and accession_number in (select acc from t) group by 1""")
    # A second copy of the acceptance time (filings index). Where they differ the later one is right: the known error runs 4-5 h early.
    c.execute(f"""update t set public_et = greatest(public_et, b.p) from (select accession_number acc,
        max(try_cast(acceptance_date_time as timestamptz)) at time zone 'America/New_York' p
        from '{HF}/stock_sec_filing.parquet' where form_type in ('4', '4/A') group by 1) b where t.acc = b.acc and b.p > t.public_et""")
    for (k, n) in c.execute("select amendment_status, count(*) from t join o using (acc) group by 1").fetchall():
        print(" ", k, n)
    c.execute("""create table j as select *, min(public_et) over (partition by cik, insider, code, tdate) seen_date,
        min(public_et) over (partition by cik, insider, code, shares) seen_size from t join o using (acc)""")
    c.execute(f"""copy (select * exclude (seen_date, seen_size) from j where amendment_status in ('original', 'added_by_amendment')
         or (amendment_status = 'amended' and parent not in (select transaction_id from t))
         or (amendment_status = 'unresolved' and public_et <= least(seen_date, seen_size)))
      to '{WORK}/trades.parquet' (format parquet, compression zstd)""")
    print("  4/A rows kept", c.execute(f"select amendment_status, count(*) from '{WORK}/trades.parquet' where form_type = '4/A' group by 1").fetchall())
    print("trades", c.execute(f"select code, count(*), count(distinct acc) from '{WORK}/trades.parquet' group by 1").fetchall())


# ------------------------------------------------------- 2. company matching
def split_factor(symbols, dates):
    """(T x N) factor: price as quoted on the day = split-adjusted price x factor."""
    sp = pd.read_parquet(HF / "stock_split_events.parquet")
    pos = {s: i for i, s in enumerate(symbols)}
    f = np.ones((len(dates), len(symbols)))
    for s, d, r in sp.itertuples(index=False):
        if s in pos:
            a, b = (float(x) for x in r.split(":"))
            if a > 0 and b > 0:
                f[dates < np.datetime64(d), pos[s]] *= a / b
    return f


def fingerprint():
    """For every (symbol, CIK): how often does a reported trade price lie inside that day's low-high range?

    Identity only. Each price is compared with the market on its own trade date.
    """
    dates, sym, H, L = panel("dates", "symbols", "H", "L")
    f = split_factor(sym, dates)
    t = pd.read_parquet(WORK / "trades.parquet", columns=["cik", "tdate", "price"]).dropna().drop_duplicates()
    day = t.tdate.to_numpy("datetime64[D]")
    i = np.searchsorted(dates, day)
    ok = (i < len(dates)) & (t.price > 0).to_numpy()
    ok[ok] = dates[i[ok]] == day[ok]
    t, i = t[ok], i[ok]
    code, ciks = pd.factorize(t.cik)
    p = t.price.to_numpy("float32")
    rows = []
    for n in range(len(sym)):
        lo, hi = (L[:, n] * f[:, n])[i] * 0.99, (H[:, n] * f[:, n])[i] * 1.01
        seen = np.bincount(code[np.isfinite(lo)], minlength=len(ciks))
        hit = np.bincount(code[(p >= lo) & (p <= hi)], minlength=len(ciks))
        k = np.flatnonzero((hit >= 3) & (hit > 0.15 * seen))
        rows += [(n, sym[n], ciks[j], seen[j], hit[j]) for j in k]
        if n % 300 == 0:
            print(n, len(rows), flush=True)
    pd.DataFrame(rows, columns=["n", "symbol", "cik", "seen", "hit"]).to_parquet(WORK / "fingerprint.parquet")


def observations(t, dates):
    """Unique (cik, day, price) trade prices on panel sessions, with the session index i."""
    t = t[["cik", "tdate", "price"]].dropna().drop_duplicates()
    t = t[t.price > 0].copy()
    day = t.tdate.to_numpy("datetime64[D]")
    t["i"] = np.minimum(np.searchsorted(dates, day), len(dates) - 1)
    return t[dates[t.i] == day]


def companies():
    """companies.parquet: (n, symbol, cik, first, last, why) = trade dates for which this CIK is this panel column.

    Current CIK: from the SEC filings index. Earlier CIKs (holding-company changes, mergers) are found by price:
    a wrong company's trades fall inside the day's range by luck in short bursts only, the right one's nearly always.
    """
    dates, sym, H, L, member = panel("dates", "symbols", "H", "L", "member")
    f = split_factor(sym, dates)
    ever = np.flatnonzero(member.any(0))
    c = db()
    cur = c.execute(f"select distinct symbol, cik, replace(upper(any_value(company_name)), ',', '') nm from '{HF}/stock_sec_filing.parquet' group by all").df()
    names = c.execute(f"""select issuer_cik cik, string_agg(distinct upper(ticker), ' ') tk, replace(upper(any_value(issuer_name)), ',', '') nm
        from read_parquet('{RAW}/transactions/*/*/*.parquet', hive_partitioning=false) group by 1""").df().set_index("cik")
    words = lambda x: set(x.replace(",", " ").replace(";", " ").split()) if isinstance(x, str) else set()
    fp = pd.read_parquet(WORK / "fingerprint.parquet")
    obs = observations(pd.read_parquet(WORK / "trades.parquet", columns=["cik", "tdate", "price"]), dates)
    obs = {k: v.sort_values("i") for k, v in obs.groupby("cik")}

    def hits(n, cik):
        o = obs.get(cik)
        if o is None:
            return np.zeros(0, int), np.zeros(0)
        lo, hi = L[o.i, n] * f[o.i, n] * 0.99, H[o.i, n] * f[o.i, n] * 1.01
        ok = np.isfinite(lo)
        return o.i.to_numpy()[ok], ((o.price.to_numpy("float32") >= lo) & (o.price.to_numpy("float32") <= hi))[ok].astype(float)

    def best_run(h):
        """Start and end of the stretch with the largest hits minus misses."""
        x = np.r_[0, np.cumsum(2 * h - 1)]
        low = np.minimum.accumulate(x)
        b = int(np.argmax(x - low))
        return int(np.argmin(x[:b + 1])), b - 1

    rows, lo_d, hi_d = [], dates[0], np.datetime64("2100-01-01")
    for n in ever:
        mine = cur[cur.symbol == sym[n]]
        tk = {sym[n]}.union(*[words(names.tk.get(k)) for k in mine.cik])
        first = {w.split()[0] for w in list(mine.nm.dropna()) + [names.nm.get(k) for k in mine.cik] if isinstance(w, str) and w.split()}
        older = []
        for cik, seen, hit in fp[(fp.n == n) & ~fp.cik.isin(mine.cik)][["cik", "seen", "hit"]].itertuples(index=False):
            nm = names.nm.get(cik)
            same_tk = bool(tk & words(names.tk.get(cik)))
            same_nm = isinstance(nm, str) and nm.split()[:1] != [] and nm.split()[0] in first and len(nm.split()[0]) > 3
            known = same_tk or same_nm
            if hit < 5 or hit / seen < (0.5 if known else 0.8):
                continue
            i, h = hits(n, cik)
            a, b = best_run(h)
            if b < a:
                continue
            rate, k, span = h[a:b + 1].mean(), b - a + 1, int((dates[i[b]] - dates[i[a]]).astype(int))
            if (known and k >= 5 and rate >= 0.9 and (span > 60 or same_tk and same_nm)) or (k >= 30 and rate >= 0.95 and span > 730):
                older.append((n, sym[n], cik, dates[i[a]], dates[i[b]], f"{'ticker/name' if known else 'price only'} {h[a:b+1].sum():.0f}/{k}", nm))
        rows += older
        for cik, nm in mine[["cik", "nm"]].itertuples(index=False):
            start = lo_d
            i, h = hits(n, cik)
            if len(mine) > 1 and len(h) >= 5 and h.mean() < 0.3:  # index lists a stranger under this ticker
                continue
            for o in older:      # another CIK owned the column before: drop my own earlier, unrelated life
                before = i <= np.searchsorted(dates, o[4])
                if before.sum() and h[before].mean() < 0.3:
                    start = max(start, o[4])
            if sym[n] == "GOLD":  # column holds Barrick until 2025, then A-Mark (now Gold.com)
                start = dates[i[h > 0][np.searchsorted(dates[i[h > 0]], np.datetime64("2025-01-01"))]]
            rows.append((n, sym[n], cik, start, hi_d, f"current {h.sum():.0f}/{len(h)}", nm))
    m = pd.DataFrame(rows, columns=["n", "symbol", "cik", "first", "last", "why", "name"])
    m.to_parquet(WORK / "companies.parquet")
    print(m.why.str.split().str[0].value_counts().to_dict())

    # Our split table misses some splits (MNST, RGR, NFE ...): a constant gap between reported and panel prices.
    # scale.parquet = that gap per US symbol and year, only when at least 5 prices agree on it and the CIK has one share class here.
    us = set(c.execute(f"select symbol from '{HF}/stock_profile.parquet' where country = 'United States'").df().symbol)
    close, gaps = panel("C")[0], []
    for n, cik, a, b in m[m.symbol.isin(us) & ~m.cik.duplicated(keep=False)][["n", "cik", "first", "last"]].itertuples(index=False):
        o = obs.get(cik)
        if o is not None:
            d = dates[o.i]
            g = pd.DataFrame({"n": n, "year": d.astype("datetime64[Y]").astype(int) + 1970, "gap": o.price.to_numpy() / (close[o.i, n] * f[o.i, n])})
            gaps.append(g[(d >= np.datetime64(a)) & (d <= np.datetime64(b)) & np.isfinite(g.gap)])
    g = pd.concat(gaps).groupby(["n", "year"]).gap.quantile([0.1, 0.5, 0.9]).unstack()
    g["k"] = pd.concat(gaps).groupby(["n", "year"]).size()
    g = g[g.k >= 5]
    one_side = (g[0.9] / g[0.1] < 1.4) & ((g[0.1] > 1.01) | (g[0.9] < 0.99))
    scale = g[0.5].where(one_side, 1.0).unstack().reindex(columns=range(2004, 2027)).astype(float).interpolate("nearest", axis=1, limit_direction="both").ffill(axis=1).bfill(axis=1)
    scale = scale.stack().rename("scale").rename_axis(["n", "year"])
    g = scale[(scale - 1).abs() > 0.01]
    g.reset_index().to_parquet(WORK / "scale.parquet")
    print("repaired symbol-years", len(g), "symbols", sorted(set(sym[g.index.get_level_values(0)])))


# --------------------------------------------------------------- 3. features
NOT_COMMON = r"PREFER|PFD|\bNOTES?\b|DEBENT|\bBONDS?\b|WARRANT|REPRESENTING EQUITY STOCK"
CUT = np.timedelta64(8 * 60 + 55, "m")   # EDGAR acceptance by 08:55 New York; SEC says 1-3 minutes to the web, limit is 9:00


def session(public, dates):
    """Last session index before the open at which a filing can be traded: open of s+1 is the first one at least 30 min later."""
    nxt = np.busday_offset(dates[-1], 1)
    cut = np.r_[dates, nxt].astype("datetime64[m]") + CUT
    return np.searchsorted(cut, np.asarray(public, "datetime64[s]"), side="left") - 1


def market_value(sym, dates, C):
    """(T x N) shares outstanding known at session s, times the close of s. Shares and close are both split-adjusted.

    A share count becomes known the day after the 10-K/10-Q it came from (same period end, else the next one filed), else after 120 days.
    """
    so = pd.read_parquet(HF / "stock_shares_outstanding.parquet")
    so = so[so.symbol.isin(set(sym)) & (so.shares_outstanding > 0) & (so.report_date >= "2004")]
    so["d"] = pd.to_datetime(so.report_date).astype("datetime64[s]")
    fl = db().execute(f"""select symbol, try_cast(report_date as date)::timestamp period, try_cast(left(acceptance_date_time, 10) as date)::timestamp filed
        from '{HF}/stock_sec_filing.parquet' where form_type in ('10-K', '10-Q', '20-F', '40-F', '10-K405', '10-KT', '10-QT')""").df().dropna()
    fl = fl.astype({"period": "datetime64[s]", "filed": "datetime64[s]"})
    so = so.sort_values("d")
    a = pd.merge_asof(so, fl.sort_values("period").rename(columns={"filed": "f1"}), left_on="d", right_on="period", by="symbol",
                      direction="nearest", tolerance=pd.Timedelta(days=6))
    a = pd.merge_asof(a.sort_values("d"), fl.sort_values("filed").rename(columns={"filed": "f2"})[["symbol", "f2"]], left_on="d", right_on="f2",
                      by="symbol", direction="forward", tolerance=pd.Timedelta(days=120))
    known = a.f1.where(a.f1 >= a.d).fillna(a.f2).fillna(a.d + pd.Timedelta(days=119)) + pd.Timedelta(days=1)
    a["s"] = np.searchsorted(dates, known.to_numpy("datetime64[D]"), side="left")
    pos = {x: i for i, x in enumerate(sym)}
    M = np.full(C.shape, np.nan)
    for x, g in a[a.s < len(dates)].sort_values(["d"]).groupby("symbol"):
        newest = -1
        for s, d, k in g.sort_values(["s", "d"])[["s", "d", "shares_outstanding"]].itertuples(index=False):
            if newest == -1 or d >= newest:      # a late filing for an older date must not replace a newer count
                M[s:, pos[x]], newest = k, d
    return M * C


def clean(t, dates, sym, C, L):
    """Attach trades to panel columns, drop what is no common-stock trade, repair dollar values."""
    m = pd.read_parquet(WORK / "companies.parquet")
    fdate = t.public_et.dt.normalize()
    t["tdate"] = np.minimum(t.tdate.fillna(fdate), fdate)
    t = t.merge(m[["n", "symbol", "cik", "first", "last"]], on="cik")
    t = t[(t.tdate >= t["first"]) & (t.tdate <= t["last"])]
    t = t[~t.security_title.fillna("").str.upper().str.contains(NOT_COMMON) & (t.price != 0) & (t.shares > 0)].copy()
    t["s"] = session(t.public_et, dates)
    t = t[t.s < len(dates)]

    # One economic trade reported in two filings (two partners of a fund, a form sent twice) counts once, at its first filing.
    key = ["n", "code", "tdate", "shares", "price", "owned"]
    t = t.sort_values(["public_et", "acc", "transaction_id"])
    g = t.groupby(key, dropna=False)
    one, me = g.acc.transform("first"), g.insider.transform("first")
    again = (t.acc != one) & ((t.insider == me) | (t.owned.notna() & ((t.own == "I") | (t.owned != t.shares))))
    t = t[~again].copy()

    # Dollar value. Market price of the trade day checks the reported one.
    i = np.minimum(np.searchsorted(dates, t.tdate.to_numpy("datetime64[D]"), side="right") - 1, t.s.to_numpy())   # never a close after s
    f = split_factor(sym, dates)
    mkt = np.where(i >= 0, C[i, t.n] * f[i, t.n], np.nan)
    sc = pd.read_parquet(WORK / "scale.parquet")
    t["year"] = t.tdate.dt.year
    gap = t.merge(sc, on=["n", "year"], how="left").scale.fillna(1).to_numpy()
    t["mkt"], t["low"] = mkt * gap, np.where(i >= 0, L[i, t.n] * f[i, t.n], np.nan) * gap
    t["gap"] = np.log(t.price / t.mkt)
    by = t.assign(a=t.gap.abs()).sort_values(["a", "mkt"]).drop_duplicates("transaction_id").set_index("transaction_id")
    for k in ("gap", "mkt", "low"):                                                     # several classes: judge by the closest one
        t[k] = t.transaction_id.map(by[k])
    us = set(pd.read_parquet(HF / "stock_profile.parquet", columns=["symbol", "country"]).query("country == 'United States'").symbol)
    home = t.symbol.isin(us)
    # US: trust prices within 10x of the market (other share classes, spin-offs). Elsewhere price may be in local money: within 25%.
    ok = np.where(home, t.gap.abs() < np.log(10), t.gap.abs() < np.log(1.25)) | (t.mkt.isna() & t.price.notna() & home)
    slip = (t.gap - np.round(t.gap / np.log(10)) * np.log(10)).abs() < 0.15            # decimal point 1-4 places off
    total = (np.log(t.price / t.shares / t.mkt).abs() < 0.15) | (t.price == t.shares)   # the total, or the share count, typed as price
    fix = home & ~ok & (slip | total | t.price.isna())
    t["usd"] = np.where(ok, t.shares * t.price, np.where(fix, t.shares * t.mkt, np.nan))
    t["repaired"] = fix
    # Code P also covers stock-plan, private and offering purchases. More than 10% below the day's low was not bought in the market.
    t = t[~(home & ok & (t.code == "P") & (t.price < 0.9 * t.low))]
    return t


def routine_or_not(t):
    """Cohen, Malloy, Pomorski (2012), per insider and company, fixed on 1 January from filings public by then.

    Needs a trade in each of the 3 years before. Same calendar month in all 3 -> routine, else opportunistic.
    Returns {(n, insider, year): True if opportunistic}.
    """
    h = pd.DataFrame({"n": t.n, "insider": t.insider, "ty": t.tdate.dt.year, "mo": t.tdate.dt.month, "py": t.public_et.dt.year})
    h = h.sort_values("py").drop_duplicates(["n", "insider", "ty", "mo"])          # first time that month became known
    h = pd.concat([h.assign(y=h.ty + k) for k in (1, 2, 3)])
    h = h[h.py < h.y]
    who = ["n", "insider", "y"]
    years = h.groupby(who).ty.nunique()
    same_month = h.groupby(who + ["mo"]).ty.nunique().groupby(who).max()
    return (same_month[years == 3] < 3).to_dict()


def active(g, dates, days):
    """How many different insiders have a filing made public in the last `days` calendar days, for every session."""
    d = np.zeros(len(dates) + 1, int)
    end = np.searchsorted(dates, g.public_et.to_numpy("datetime64[D]") + np.timedelta64(days, "D"), side="left")
    for _, k in g.assign(end=end)[["insider", "s", "end"]].groupby("insider"):
        last = -1
        for a, b in sorted(zip(k.s, k.end)):
            a = max(a, last)
            if b > a:
                d[a] += 1
                d[b] -= 1
                last = b
    return np.cumsum(d)[:-1]


def build(t, first_form4, dates, sym, C, member, mcap):
    """The output table, from cleaned trades `t` and {n: sessions with any Form 4} `first_form4`."""
    opp = routine_or_not(t)
    is_opp = np.array([opp.get(k, False) for k in zip(t.n, t.insider, t.public_et.dt.year)], bool) & ~t.plan.to_numpy()
    buy = (t.code == "P").to_numpy()
    use = {"buy_usd": buy, "sell_usd": ~buy, "ceo_cfo_buy_usd": buy & t.ceo_cfo.to_numpy(), "opportunistic_buy_usd": buy & is_opp, "opportunistic_sell_usd": ~buy & is_opp}
    ev = pd.DataFrame({k: t[v].groupby(["n", "s"]).usd.sum(min_count=1) for k, v in use.items()})
    day0 = np.datetime64("2006-01-03")                                            # first filing in the source
    ok30, ok90, okcl = (int(np.searchsorted(dates, day0 + np.timedelta64(x, "D"))) for x in (30, 90, 120))
    back90 = np.searchsorted(dates, dates - np.timedelta64(90, "D"), side="right")  # first session of the last 90 days
    byn, rows = {n: g for n, g in t.groupby("n")}, []
    for n, filed in first_form4.items():
        g = byn.get(n)
        b30 = b90 = s90 = np.zeros(len(dates), int)
        if g is not None:
            b30, b90 = (active(g[g.code == "P"], dates, x) for x in (30, 90))
            s90 = active(g[g.code == "S"], dates, 90)
        hi = b30 >= 3
        c = np.r_[0, np.cumsum(hi)]
        new = hi & (c[np.arange(len(dates))] - c[back90] == 0)
        new[:okcl] = False
        ratio = np.where(b90 + s90 > 0, (b90 - s90) / np.maximum(b90 + s90, 1), 0.0)
        mem = member[:, n]
        known = np.zeros(len(dates), bool)
        known[max(filed[0], ok30):] = True                                         # no Form 4 yet: unknown, not zero
        turn = np.r_[True, (np.diff(b30) != 0) | (np.diff(ratio) != 0)]
        enter = np.r_[True, mem[1:] & ~mem[:-1]] | np.r_[False, known[1:] & ~known[:-1]]
        enter[ok90] = True
        last = np.searchsorted(filed, np.arange(len(dates)), side="right") - 1
        alive = (last >= 0) & (np.arange(len(dates)) - filed[np.maximum(last, 0)] < 275)   # a Form 4 in the last ~400 days
        want = mem & known & (turn | (enter & alive) | new)
        if n in ev.index.get_level_values(0):
            e = ev.loc[n].index.to_numpy()
            want[e[mem[e]]] = True
        s = np.flatnonzero(want)
        rows.append(pd.DataFrame({"n": n, "s": s, "n_buyers_30d": np.where(known[s], b30[s], np.nan), "cluster": np.where(new[s], 1.0, np.nan),
                                  "net_buy_ratio_90d": np.where(known[s] & (s >= ok90), ratio[s], np.nan)}))
    x = pd.concat(rows).merge(ev.reset_index(), on=["n", "s"], how="left")
    x["buy_usd_to_mcap"] = x.buy_usd / mcap[x.s, x.n]
    x.insert(1, "symbol", sym[x.n])
    cols = ["n", "symbol", "s", "buy_usd", "sell_usd", "n_buyers_30d", "cluster", "ceo_cfo_buy_usd", "net_buy_ratio_90d",
            "opportunistic_buy_usd", "opportunistic_sell_usd", "buy_usd_to_mcap"]
    x = x[cols].sort_values(["n", "s"]).reset_index(drop=True)
    return x.astype({"n": "int32", "s": "int32"})


def filed_sessions(dates):
    """{n: sorted sessions on which any Form 4 of the company (grants and options too) became public}."""
    m = pd.read_parquet(WORK / "companies.parquet")
    c = db()
    c.register("m", m[["n", "cik"]].drop_duplicates())
    a = c.execute(f"""select distinct n, date_trunc('minute', knowledge_date at time zone 'America/New_York') p
        from read_parquet('{RAW}/transactions/*/*/*.parquet', hive_partitioning=false) t join m on m.cik = t.issuer_cik""").df()
    a["s"] = session(a.p, dates)
    return {n: np.unique(g.s[g.s < len(dates)]) for n, g in a.groupby("n")}


def features():
    dates, sym, C, L, member = panel("dates", "symbols", "C", "L", "member")
    C = C.astype(float)
    t = clean(pd.read_parquet(WORK / "trades.parquet"), dates, sym, C, L)
    t.to_parquet(WORK / "clean.parquet")
    x = build(t, filed_sessions(dates), dates, sym, C, member, market_value(sym, dates, C))
    x.to_parquet(OUT, index=False)
    print(len(x), x.notna().sum().to_dict())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
