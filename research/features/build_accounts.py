"""Company accounts as they were known at the time -> features/accounts.parquet

python3 -I build_accounts.py [out.parquet] [cutoff 'YYYY-MM-DD HH:MM:SS' New York] [symbol,symbol,...]
The cutoff drops every raw record that became public later (used by the shift test).

Two kinds of columns:
  no suffix  first-reported SEC XBRL numbers (ZipLime/company-fundamentals, 2009+), dated by the filing itself
  _tv        vendor tables holding TODAY'S version of the number (EPS, shares), dated by the real filing: look-ahead in
             the value, not in the date. They are the only source before XBRL.
Levels are dated by the 10-Q/10-K. eps_sue, rev_sue, both_surprise, eps_sue_tv are events dated by the earnings 8-K.
"""
import sys, os, math, bisect, shutil, subprocess
from fractions import Fraction
import duckdb, numpy as np, pandas as pd

S = os.environ["SIGNAL_WORK"] + "/"
B, H, W = S + "b6/data/", S + "hfdata/", S + "b6/work/accounts/"
NY = "at time zone 'America/New_York'"
STALE = pd.Timedelta(days=400)                       # a level older than this is unknown
FORMS = "'10-K','10-Q','10-KT','10-QT','10-K/A','10-Q/A','20-F','20-F/A','40-F','40-F/A','6-K','S-1','S-1/A','10-12B','10-12B/A'"
MAIN = "'10-K','10-Q','10-KT','10-QT','20-F','40-F'"  # filings that create a row
FLOW = ["revenue", "cost_of_revenue", "gross_profit", "operating_income", "pretax_income", "interest_expense",
        "net_income", "net_income_to_common", "operating_cash_flow", "eps_diluted", "shares_basic_weighted", "shares_diluted_weighted"]
STOCK = ["total_assets", "total_liabilities", "current_assets", "current_liabilities", "long_term_debt", "shares_outstanding"]
LEVEL = ["gross_profitability", "operating_profitability", "accruals", "asset_growth", "share_growth", "sales_growth",
         "d_margin", "f_score", "f_score_partial", "earnings_yield", "cash_flow_yield", "earnings_yield_tv", "share_growth_tv"]
EVENT = ["rev_sue", "eps_sue", "both_surprise", "eps_sue_tv"]
NO_FIN = ["gross_profitability", "operating_profitability", "accruals", "d_margin", "f_score", "f_score_partial", "cash_flow_yield"]
SCALE = 300                                          # a ratio of two years beyond this is a unit error, not growth
nan = float("nan")


def session_of(ts, dates):
    """Last session s whose next open is at least 30 minutes after ts (New York clock)."""
    d = np.datetime64(ts.date(), "D")
    j = int(np.searchsorted(dates, d))
    early = ts.hour * 3600 + ts.minute * 60 + ts.second <= 9 * 3600
    return j if j < len(dates) and dates[j] == d and not early else j - 1


def db():
    c = duckdb.connect()
    c.sql("set threads=1; set memory_limit='2GB'; set TimeZone='America/New_York'; set enable_progress_bar=false")
    return c


def total_revenue(c):
    """The curated table prefers "revenue from contracts" to "Revenues", which leaves out rent, interest and the like (a
    warehouse owner shows $0.4m of $0.5bn). Pull the plain `Revenues` tag out of the raw facts, one quarter at a time."""
    path = W + "revenues_tag.parquet"
    if not os.path.exists(path):
        for y in range(2018, 2027):                       # the contracts tag did not exist before 2018
            for q in range(1, 5):
                k, part = f"{y}q{q}", W + f"rev_{y}q{q}.parquet"
                if os.path.exists(part) or (y, q) > (2026, 3): continue
                subprocess.run([sys.executable, "-I", S + "b6/dl.py", "ZipLime/company-fundamentals", W + "facts", f"data/facts/knowledge_quarter={k}"], check=True)
                f = W + f"facts/data/facts/knowledge_quarter={k}"
                c.sql(f"""copy (select accession_number, period_end, quarters, max(value) total from read_parquet('{f}/*.parquet')
                    where tag = 'Revenues' and unit = 'USD' and is_standard_taxonomy and quarters between 1 and 4 and value > 0 group by all) to '{part}' (format parquet)""")
                shutil.rmtree(f)
        c.sql(f"copy (from read_parquet('{W}rev_*.parquet')) to '{path}' (format parquet)")
    return f"read_parquet('{path}')"


def cik_map(c, syms, start, end):
    """symbol -> [(cik, valid until)]: today's filer first, then the filer that held the same ticker just before it."""
    c.register("sy", pd.DataFrame({"symbol": syms}))
    cur = dict(c.sql(f"""select symbol, arg_max(cik, filing_date) from '{H}stock_sec_filing.parquet' join sy using(symbol) group by 1""").fetchall())
    ids = c.sql(f"""select cik, value, valid_from a, valid_to b from '{B}secmaster/data/identifiers/part-00000.parquet' where kind='ticker'""").df()
    by_t, by_c = {k: g for k, g in ids.groupby("value")}, {k: g for k, g in ids.groupby("cik")}
    out, pred = {}, []
    for s in syms:
        k = cur.get(s)
        if k is None and s in by_t:                       # delisted lately: whoever held the ticker when the price series ended
            g, p1 = by_t[s], pd.Timestamp(end[s])
            g = g[(g.a <= p1) & (g.b >= p1 - pd.Timedelta(days=150))]
            if len(g): k = g.cik[(g.b - g.a).idxmax()]
        if k is None:
            continue
        out[s] = [(k, None)]
        for _ in range(2):
            g = by_c.get(out[s][-1][0])
            if g is None:
                break
            a0 = g.a.min()
            if a0 <= pd.Timestamp("2006-06-30") or start[s] > np.datetime64(a0, "D") - np.timedelta64(30, "D"):
                break                                # no older filer needed, or no price before the change
            old = pd.concat([by_t[v] for v in g.value[g.a <= a0 + pd.Timedelta(days=60)]])
            old = old[(old.cik != out[s][-1][0]) & (old.b >= a0 - pd.Timedelta(days=270)) & (old.b <= a0 + pd.Timedelta(days=60)) & (old.a < a0 - pd.Timedelta(days=180))]
            if not len(old):
                break
            out[s].append((old.sort_values("b").cik.iloc[-1], a0)); pred.append((s, *out[s][-2:]))
    return out, pred


class Facts:
    """Value of each (concept, period end month, length in quarters) in the filing that reported it first.

    Year-ago figures come from that same filing (`ago`), so both sides of a change share one accounting and split basis;
    when the filing shows none, the year-ago figure is the one first reported back then. Nothing is read before its filing."""
    def __init__(self, g, splits):
        self.f, self.same = {}, {}
        m = (g.period_end.dt.year * 12 + g.period_end.dt.month).to_numpy()
        q, acc = g.quarters.to_numpy(), list(g.acc)
        for col in FLOW + STOCK:
            v, d, every, inst = g[col].to_numpy(float), {}, {}, col in STOCK
            for i in np.flatnonzero(np.isfinite(v)):      # rows are sorted by acceptance time: first one wins
                if not inst and not 1 <= q[i] <= 4: continue
                x = v[i]
                if col == "eps_diluted": x = x / factor(splits, acc[i])
                if col.startswith("shares_"): x = x * factor(splits, acc[i])
                key = (m[i], 0 if inst else q[i])
                d.setdefault(key, (acc[i], x)); every.setdefault((*key, acc[i]), x)
            self.f[col], self.same[col] = d, every

    def find(self, col, m, q, t, also=None):
        # period ends are rounded to a month end and can wobble by one; share counts of other months are stock sales
        for k in (m,) if col == "shares_outstanding" else (m, m - 1, m + 1):
            r = self.f[col].get((k, q))
            if r and (r[0] <= t or r[0] == also): return k, *r
        return m, None, nan

    def get(self, col, m, q, t, also=None):
        return self.find(col, m, q, t, also)[2]

    def ago(self, col, m, q, t, also=None):
        """The period a year before (m, q), as printed next to (m, q)."""
        k, acc, _ = self.find(col, m, q, t, also)
        for j in (k - 12,) if col == "shares_outstanding" else (k - 12, k - 13, k - 11):
            if (j, q, acc) in self.same[col]: return self.same[col][(j, q, acc)]
        return self.get(col, m - 12, q, t, also)

    def quarter(self, col, m, t, also=None, read="get"):
        g = getattr(self, read)
        v = g(col, m, 1, t, also)
        for k in (2, 3, 4):
            if v == v: break
            x = g(col, m - 3, k - 1, t, also)
            v = g(col, m, k, t, also) - x
            # a last quarter far out of line means the 10-K and the 10-Q call different lines "revenue"
            if col == "revenue" and not 0.05 < v * (k - 1) / (x or nan) < 20: v = nan
        return v

    def ttm(self, col, m, t):
        v = self.get(col, m, 4, t)
        for k in (3, 2, 1):
            if v == v: break
            v = self.get(col, m - 3 * k, 4, t) + self.get(col, m, k, t) - self.ago(col, m, k, t)
        return v if v == v else sum(self.quarter(col, m - 3 * j, t) for j in range(4))

    def ttm_ago(self, col, m, t):
        v = self.ago(col, m, 4, t)
        for k in (3, 2, 1):
            if v == v: break
            v = self.ago(col, m - 3 * k, 4, t) + self.ago(col, m, k, t) - self.ago(col, m - 12, k, t)
        return v if v == v else sum(self.quarter(col, m - 3 * j, t, read="ago") for j in range(4))

    def sue(self, col, m, t, also):
        now = self.quarter(col, m, t, also)
        d = [now - self.quarter(col, m, t, also, "ago")]
        for j in range(1, 9):
            x, y = self.quarter(col, m - 3 * j, t), self.quarter(col, m - 3 * j, t, None, "ago")
            if col == "revenue" and not now / SCALE < x < now * SCALE: x = nan       # filed in other units
            d.append(x - y)
        return standardize(d[0], d[1:], now)


def standardize(now, past, level):
    """Seasonal change over the standard deviation of the eight before it (at least four)."""
    past = [x for x in past if x == x]
    if now != now or len(past) < 4: return nan
    sd = np.std(past, ddof=1)
    return now / sd if sd > 1e-4 * abs(level) and sd > 0 else nan


def factor(splits, after):
    """Product of the true splits that happened after a moment: as-filed shares x factor = today's share basis."""
    return math.prod(r for d, r, true in splits if true and d > after)


def is_split(r):
    return r < Fraction(4, 5) or min(r.numerator, r.denominator) <= 20   # 7:1, 3:2, 1:112; the rest (1398:1000) are spin-off price factors


def ratios(F, m, t):
    """Every level value for the period ending in month m, from what was on file at t."""
    now, ago = lambda c: F.ttm(c, m, t), lambda c: F.ttm_ago(c, m, t)
    I, I0 = lambda c: F.get(c, m, 0, t), lambda c: F.ago(c, m, 0, t)
    pos = lambda x: x if x > 0 else nan
    div = lambda a, b: a / b if b else nan
    A, A0, rev, rev0 = pos(I("total_assets")), pos(I0("total_assets")), pos(now("revenue")), pos(ago("revenue"))
    if rev / A > 100: A = nan                              # assets in thousands, sales in units
    if not 1 / SCALE < A / A0 < SCALE: A0 = nan
    if not 1 / SCALE < rev / rev0 < SCALE: rev0 = nan      # thousands against units, or a company without sales
    def gross(T, sales):
        g = T("gross_profit")
        x = sales - T("cost_of_revenue")
        return g if g == g else x if x < 1.5 * A else nan      # beyond that the cost line tagged is only a part (Murphy USA)
    def oper(T):
        o = T("operating_income")
        return o if o == o else T("pretax_income") + T("interest_expense")
    def shares(read):
        """Basic, diluted and balance-sheet count, each in the unit that net income / EPS implies (some filers report thousands)."""
        get = lambda c, q: getattr(F, read)(c, m, q, t)
        e, q = max(((abs(get("eps_diluted", q)), q) for q in (1, 4, 2, 3)), key=lambda x: x[0] if x[0] == x[0] else -1)
        implied = div(abs(get("net_income", q)), e)
        sheet = get("shares_outstanding", 0)
        ref = implied if implied > 0 else pos(sheet)
        def unit(x):
            if not x > 0 or not ref > 0: return pos(x)
            return next((x * u for u in (1, 1e3, 1e6, 1e-3, 1e-6) if 0.4 < x * u / ref < 2.5), nan if implied > 0 else x)
        avg = lambda c: next((x for x in (get(c, q) for q in (1, 4, 2, 3)) if x > 0), nan)
        return [unit(avg("shares_basic_weighted")), unit(avg("shares_diluted_weighted")), unit(sheet)]
    mrg = lambda o, s: o / s if abs(o / s) < SCALE else nan   # margin of a company with next to no sales: unknown
    gp, gp0, op, op0 = gross(now, rev), gross(ago, rev0), oper(now), oper(ago)
    ni, ni0, cf = now("net_income"), ago("net_income"), now("operating_cash_flow")
    if max((abs(x) for x in (gp, op, ni, cf) if x == x), default=0) > 20 * A: A = nan   # same unit error, seen through profits
    N, N0 = shares("get"), shares("ago")
    grow = next((a / b - 1 for a, b in zip(N, N0) if a == a and b == b), nan)
    if not 1 / SCALE < grow + 1 < SCALE: grow = nan
    n = next((x for x in (N[1], N[0], N[2]) if x == x), nan)   # diluted average first: it counts every class and no treasury shares
    lev, lev0 = I("long_term_debt") / A, I0("long_term_debt") / A0
    if not (lev == lev and lev0 == lev0): lev, lev0 = I("total_liabilities") / A, I0("total_liabilities") / A0
    cr, cr0 = div(I("current_assets"), I("current_liabilities")), div(I0("current_assets"), I0("current_liabilities"))
    tests = [(ni / A, 0), (cf / A, 0), (ni / A, ni0 / A0), (cf, ni), (-lev, -lev0), (cr, cr0), (-grow, -1e-9), (gp / rev, gp0 / rev0), (rev / A, rev0 / A0)]
    pts = [float(a > b) for a, b in tests if a == a and b == b]
    nic = now("net_income_to_common")
    return dict(gross_profitability=gp / A, operating_profitability=op / A, accruals=(ni - cf) / A, asset_growth=A / A0 - 1,
                share_growth=grow, sales_growth=rev / rev0 - 1, d_margin=mrg(op, rev) - mrg(op0, rev0),
                f_score=sum(pts) if len(pts) == 9 else nan, f_score_partial=9 * sum(pts) / len(pts) if len(pts) >= 7 else nan,
                _ni=nic if nic == nic else ni, _cf=cf, _n=n)


def release(ann, lo, t):
    """The last earnings 8-K from seven days after the quarter end up to the filing; the filing itself when there is none."""
    i = bisect.bisect_right(ann, t) - 1
    return ann[i] if i >= 0 and ann[i] >= lo else t


def main(out, cutoff="2100-01-01 00:00:00", only=None, verbose=True):
    z = np.load(S + "bt/panel.npz", allow_pickle=True)
    dates, sym, member, C = z["dates"].astype("datetime64[D]"), z["symbols"].astype(str), z["member"], z["C"]
    c = db()
    use = [n for n in np.flatnonzero(member.any(0)) if only is None or sym[n] in only]
    start = {sym[n]: dates[np.flatnonzero(np.isfinite(C[:, n]))[0]] for n in use}
    end = {sym[n]: dates[np.flatnonzero(np.isfinite(C[:, n]))[-1]] for n in use}
    cmap, pred = cik_map(c, [sym[n] for n in use], start, end)
    if verbose: print("symbols", len(use), "with CIK", len(cmap), "older filers", len(pred))
    c.register("ck", pd.DataFrame({"cik": sorted({k for v in cmap.values() for k, _ in v})}))
    c.register("sy", pd.DataFrame({"symbol": [sym[n] for n in use]}))
    cols = ", ".join(FLOW + STOCK)
    wide = c.sql(f"""select w.cik, w.accession_number an, w.form, w.period_end, w.quarters,
            (w.accepted_at {NY}) + interval 30 second acc, {cols}
        from read_parquet('{B}fund/data/fundamentals_wide/**/*.parquet') w join ck using(cik)
        where w.form in ({FORMS}) and coalesce(w.currency, 'USD') = 'USD' and w.accession_number not in (   -- foreign filers mix currencies
            select accession_number from read_parquet('{B}fund/data/fundamentals_wide/**/*.parquet') where currency <> 'USD' and form not like '10-%') and (w.accepted_at {NY}) + interval 30 second <= timestamp '{cutoff}' and w.period_end <= w.filed_date + 31
        order by acc, w.accession_number, w.period_end, w.quarters""").df()
    wide["period_end"] = pd.to_datetime(wide.period_end)
    wide.loc[wide.total_assets < 1e6, "total_assets"] = nan                     # filed in thousands or millions
    tot = c.sql(f"select * from {total_revenue(c)}").df(); tot["period_end"] = pd.to_datetime(tot.period_end)
    tot = wide[["an", "period_end", "quarters"]].merge(tot, how="left", left_on=["an", "period_end", "quarters"], right_on=["accession_number", "period_end", "quarters"]).total
    wide["revenue"] = np.fmax(wide.revenue.to_numpy(float), tot.to_numpy(float))
    wide.loc[wide.net_income.isna() & (wide.eps_diluted.abs() > 100), "eps_diluted"] = nan
    wide.loc[(wide.net_income / wide.eps_diluted).abs() < 5e4, "eps_diluted"] = nan  # a total tagged as a per-share figure
    wide.loc[wide.eps_diluted.abs() > 5e3, "eps_diluted"] = nan
    fil = c.sql(f"""select cik, accession_number an, form, period_end pe, (accepted_at {NY}) + interval 30 second acc, try_cast(sic as int) sic
        from read_parquet('{B}fund/data/filings/**/*.parquet') join ck using(cik)
        where form in ({MAIN}) and (accepted_at {NY}) + interval 30 second <= timestamp '{cutoff}' and period_end is not null order by acc""").df()
    fil["pe"] = pd.to_datetime(fil.pe)
    ann = c.sql(f"""select cik, (announced_at {NY}) a from '{B}ecal/data/announcements/part-00000.parquet' join ck using(cik)
        where form='8-K' and (announced_at {NY}) <= timestamp '{cutoff}' order by a""").df()
    spl = c.sql(f"select symbol, cast(report_date as date) d, split_factor f from '{H}stock_split_events.parquet' join sy using(symbol) order by 2").df()
    # vendor tables; a filing date without a trustworthy clock counts as public at the end of that day
    old = c.sql(f"""select symbol, try_cast(nullif(report_date,'') as date) pe, min(cast(filing_date as timestamp) + to_seconds(86399)) t
        from '{H}stock_sec_filing.parquet' join sy using(symbol)
        where form_type in ({MAIN}) and nullif(report_date,'') is not null group by 1, 2 having t <= timestamp '{cutoff}' order by t""").df()
    eps = c.sql(f"select symbol, cast(report_date as date) d, nullif(eps::double, 0) v from '{H}stock_tailing_eps.parquet' join sy using(symbol) where report_date >= '2000' order by 2").df()
    shs = c.sql(f"select symbol, cast(report_date as date) d, shares_outstanding::double v from '{H}stock_shares_outstanding.parquet' join sy using(symbol) where report_date >= '2002' and shares_outstanding > 0 order by 2").df()
    G = {k: dict(tuple(x.groupby(key))) for k, x, key in (("w", wide, "cik"), ("f", fil, "cik"), ("a", ann, "cik"), ("s", spl, "symbol"), ("o", old, "symbol"), ("e", eps, "symbol"), ("h", shs, "symbol"))}
    del wide
    month_end = np.flatnonzero(np.diff(dates.astype("datetime64[M]").astype(int)))
    last_s = session_of(pd.Timestamp(cutoff), dates)
    parts, log = [], []

    for n in use:
        s0, levels, events = sym[n], [], {}
        g = G["s"].get(s0)
        splits = [] if g is None else [(pd.Timestamp(d), *(lambda r: (float(r), is_split(r)))(Fraction(f.split(":")[0]) / Fraction(f.split(":")[1])))
                                       for d, f in zip(g.d, g.f) if float(f.split(":")[0]) > 0 and float(f.split(":")[1]) > 0]
        def pick(kind, tcol):                             # an older filer counts only until the new one first files
            got, until = [], None
            for k, _ in cmap.get(s0, []):
                x = G[kind].get(k)
                if x is None: continue
                if until is not None: x = x[x[tcol] < until]
                if len(x): got.append(x); until = x[tcol].min()
            return pd.concat(got[::-1]).sort_values(tcol, kind="stable") if got else None
        near = lambda q, days, x: nan if x is None or not len(x[0]) else (lambda i: x[1][i] if abs(x[0][i] - q) <= np.timedelta64(days, "D") else nan)(int(np.abs(x[0] - q).argmin()))
        E, N = [None if x is None else (x.d.to_numpy("datetime64[D]"), x.v.to_numpy(float)) for x in (G["e"].get(s0), G["h"].get(s0))]
        w, f, a = pick("w", "acc"), pick("f", "acc"), pick("a", "a")
        ann_t = [] if a is None else list(a.a)
        # --- first-reported numbers
        if w is not None and f is not None:
            F, newest = Facts(w, splits), None
            for an, form, pe, t, sic in zip(f.an, f.form, f.pe, f.acc, f.sic):
                if newest is not None and pe <= newest: continue      # late or repeated report of an older period
                newest, m = pe, pe.year * 12 + pe.month
                v = ratios(F, m, t); v["_nv"] = near(np.datetime64(pe.date(), "D"), 45, N)
                if form in ("20-F", "40-F"): v["_n"] = nan           # depositary shares stand for an unknown number of shares
                if 6000 <= (0 if pd.isna(sic) else sic) <= 6411:
                    v.update({k: nan for k in NO_FIN}); v["_cf"] = nan
                levels.append((t, v))
                r = release(ann_t, pe + pd.Timedelta(days=7), t)
                e = dict(rev_sue=F.sue("revenue", m, r, t), eps_sue=F.sue("eps_diluted", m, r, t))
                x, y = e["rev_sue"], e["eps_sue"]
                e["both_surprise"] = nan if x != x or y != y else float(np.sign(x)) if x * y > 0 else 0.0
                events.setdefault(session_of(r, dates), {}).update(e)
                log.append((s0, an, form, pe, t, r))
        # --- vendor numbers (today's version)
        o = G["o"].get(s0)
        if o is not None:
            filed = [(pe, t, True) for pe, t in zip(o.pe, o.t)]
            if len(cmap.get(s0, [])) > 1 and E is not None:   # an older filer's filings are not in that index: use its earnings 8-K
                first = min(x[0] for x in filed)
                for q in E[0]:
                    q = pd.Timestamp(q); r = release(ann_t, q + pd.Timedelta(days=7), q + pd.Timedelta(days=75))
                    if q < first - pd.Timedelta(days=25) and r != q + pd.Timedelta(days=75): filed.append((q, r, False))
            newest = None
            for pe, t, full in sorted(filed, key=lambda x: (x[1], x[0])):
                if newest is not None and pe <= newest: continue
                newest, q = pe, np.datetime64(pe.date(), "D")
                back = lambda k: q - np.timedelta64(round(91.3 * k), "D")
                e = [near(back(k), 25, E) for k in range(13)]
                d = [e[k] - e[k + 4] for k in range(9)]
                n1, n0 = near(q, 20, N), near(back(4), 20, N)
                levels.append((t, dict(share_growth_tv=n1 / n0 - 1 if full else nan, _eps=sum(e[:4]))))
                r = release(ann_t, pe + pd.Timedelta(days=7), t)
                events.setdefault(session_of(r, dates), {})["eps_sue_tv"] = standardize(d[0], d[1:], e[0])
        if not levels: continue
        # --- rows: when a filing becomes tradable, when the stock joins the universe, and at each month end
        levels.sort(key=lambda x: x[0])
        ls = [session_of(t, dates) for t, _ in levels]
        mem = member[:, n]
        joins = np.flatnonzero(mem & ~np.append(False, mem[:-1]))
        when = sorted({int(s) for s in [*ls, *events, *joins, *month_end] if 0 <= s <= last_s and mem[s]})
        now, i = {}, 0
        for s in when:
            while i < len(levels) and ls[i] <= s:
                now.update({k: (x, levels[i][0]) for k, x in levels[i][1].items() if x == x}); i += 1
            close = pd.Timestamp(dates[s]) + pd.Timedelta(hours=16)
            get = lambda k: now[k][0] if k in now and close - now[k][1] <= STALE else nan
            row = {k: get(k) for k in LEVEL}
            px = C[s, n]
            # shares are on today's basis and so is the close, apart from spin-off factors, which only the price carries
            spin = math.prod(r for d, r, true in splits if not true and d > close)
            cap = get("_n") * px * spin
            # plausibility only: blank when the count is over 5x off the vendor's (Berkshire reports class A equivalents)
            if get("_nv") == get("_nv") and not 0.2 < get("_n") / get("_nv") < 5: cap = nan
            if cap > 0: row.update(earnings_yield=get("_ni") / cap, cash_flow_yield=get("_cf") / cap)
            if px > 0: row["earnings_yield_tv"] = get("_eps") / px
            for k, top in (("earnings_yield_tv", 1000), ("share_growth_tv", SCALE)):   # broken vendor rows
                if not abs(row[k]) < top: row[k] = nan
            row.update(events.get(s, {}))
            parts.append((n, s0, s, *(row.get(k, nan) for k in LEVEL + EVENT)))
    df = pd.DataFrame(parts, columns=["n", "symbol", "s", *LEVEL, *EVENT]).astype({"n": "int32", "s": "int32"})
    df = df[df[LEVEL + EVENT].notna().any(axis=1)].replace([np.inf, -np.inf], nan).sort_values(["n", "s"]).reset_index(drop=True)
    assert not df.duplicated(["n", "s"]).any() and member[df.s, df.n].all()
    df.to_parquet(out, index=False)
    return df, pd.DataFrame(log, columns=["symbol", "an", "form", "pe", "t", "r"]), pred


if __name__ == "__main__":
    a = sys.argv[1:]
    df, log, pred = main(a[0] if a else S + "b6/features/accounts.parquet", *(a[1:2] or ["2100-01-01 00:00:00"]), only=set(a[2].split(",")) if len(a) > 2 else None)
    log.to_parquet(S + "b6/work/accounts/statements_log.parquet", index=False)
    pd.DataFrame([(s, x[0], y[0], str(y[1])[:10]) for s, x, y in pred], columns=["symbol", "cik", "older_cik", "changed"]).to_csv(S + "b6/work/accounts/older_filers.csv", index=False)
    print(len(df), "rows"); print(df.drop(columns=["n", "symbol", "s"]).describe().T.to_string())
