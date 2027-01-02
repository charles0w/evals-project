"""Family "holders": who owns the stock. Rebuilds three tables in b6/features from the raw files.

  python3 -I build_holders.py extract|bridge|holders|congress|surprise|all

Row (n, s) holds only what was public by 09:00 New York time on session s+1.
Raw files: b6/data/{f13,congress,surprise,secmaster,ecal}, hfdata, and the exact 13F positions
(2.8 GB, ZipLime/institutional-portfolio-13f data/positions) in work/holders/raw_f13positions.
The published f13 `features` table is not used for the values: it counts a manager that files for the
first time as a new holder, and it splits a company in two when its ticker changes (see README notes).
"""
import glob
import os
import sys

import duckdb
import numpy as np
import pandas as pd

R = os.environ["SIGNAL_WORK"] + "/"
B, H, W, OUT = R + "b6/data/", R + "hfdata/", R + "b6/work/holders/", R + "b6/features/"
POS = W + "raw_f13positions/data/positions/fund_portfolios.delta/knowledge_year={}/*.parquet"
YEARS = range(2013, 2027)
NY = "America/New_York"

z = np.load(R + "bt/panel.npz", allow_pickle=True)
D, C, M, SYM = z["dates"].astype("datetime64[D]"), z["C"], z["member"], z["symbols"].astype(str)
DAY = D.astype(int)
CUTOFF = (D.astype("datetime64[m]") + np.timedelta64(9 * 60, "m"))      # 09:00 New York on each session


def db():
    c = duckdb.connect()
    c.sql(f"set threads=1; set memory_limit='2GB'; set TimeZone='{NY}'; set temp_directory='{W}tmp'")
    return c


# ---------------------------------------------------------------- sessions
def session_of(ts):
    """New York timestamps -> s, the session before the first open at least 30 minutes later."""
    return np.searchsorted(CUTOFF, np.asarray(ts, "datetime64[s]"), "left") - 1


def last_session(day):
    """Calendar days -> the last session on or before each day."""
    return np.searchsorted(D, np.asarray(day, "datetime64[D]"), "right") - 1


# ---------------------------------------------------------------- splits and raw prices
def splits():
    """Yahoo's split table. `share` is False for a spin-off price factor (1281:1000), which changes no share count."""
    s = db().sql(f"select symbol, report_date::date sd, split_factor f from '{H}stock_split_events.parquet'").df()
    a = s.f.str.split(":", expand=True).astype(float)
    s["r"], s["share"] = a[0] / a[1], ~((a[0] >= 500) | (a[1] >= 500))
    s["sd"] = s.sd.to_numpy("datetime64[D]")
    s = s[s.symbol.isin(SYM) & (s.r > 0)].sort_values(["symbol", "r", "sd"])
    twice = (s.symbol == s.symbol.shift()) & (s.r == s.r.shift()) & (s.sd - s.sd.shift() <= pd.Timedelta(days=7))
    return s[~twice].sort_values(["symbol", "sd"]).reset_index(drop=True)       # EDU and SVC list one split on two days


SP = splits()
SPG = {k: (g.sd.to_numpy("datetime64[D]"), g.r.to_numpy(), g.share.to_numpy()) for k, g in SP.groupby("symbol")}


def factor(n, lo, hi=None, share_only=False):
    """Product of the split factors of stock n with lo < date <= hi."""
    if SYM[n] not in SPG:
        return 1.0
    d, r, sh = SPG[SYM[n]]
    k = (d > lo) & ((d <= hi) if hi is not None else True) & (sh | (not share_only))
    return r[k].prod()


def raw_close(n, i):
    """The close as it printed on session i: the panel is split-adjusted to today."""
    return np.array([C[b, a] * factor(a, D[b]) for a, b in zip(n, i)])


# ---------------------------------------------------------------- 13F extract and the CUSIP bridge
Q_SQL = "last_day(make_date(year(event_date),((month(event_date)-1)//3+1)*3,1))"


def extract():
    """Per knowledge year: median implied price of every CUSIP (reports filed by the 45-day deadline, so later ones
    cannot change which CUSIP is which), who reported, and positions in our stocks."""
    c = db()
    os.makedirs(W + "pos", exist_ok=True)
    for y in YEARS:
        c.sql(f"""copy (select cusip, {Q_SQL} q, median(value_usd/shares) ip, count(*) nm from '{POS.format(y)}'
                  where operation='UPSERT' and put_call is null and not coalesce(value_flagged,false)
                  and shares>0 and value_usd>0 and knowledge_date <= ({Q_SQL} + interval 46 day)::timestamptz
                  group by 1,2 having count(*)>=3) to '{W}pos/pr{y}.parquet'""")
        c.sql(f"""copy (select manager_cik::int m, {Q_SQL} q, min(knowledge_date) kd from '{POS.format(y)}'
                  where operation='UPSERT' group by 1,2) to '{W}pos/rep{y}.parquet'""")
    candidates().to_parquet(W + "cand.parquet")
    for y in YEARS:
        c.sql(f"""copy (select manager_cik::int m, {Q_SQL} q, cusip, knowledge_date kd, revision rev,
                  operation='UPSERT' up, shares::double sh, coalesce(value_flagged,false) vf from '{POS.format(y)}'
                  where put_call is null and operation in ('UPSERT','RETRACT')
                  and cusip in (select cusip from '{W}cand.parquet')) to '{W}pos/p{y}.parquet'""")


def prices():
    """One implied quarter-end price per CUSIP (value / shares, median over managers) next to quarter ends."""
    p = pd.concat([pd.read_parquet(f"{W}pos/pr{y}.parquet") for y in YEARS])
    p = p.sort_values("nm").drop_duplicates(["cusip", "q"], keep="last")
    p["q"] = pd.to_datetime(p.q)
    return p[(p.q >= "2012-12-31") & (p.q <= pd.Timestamp(D[-1]))]


def cusip_map():
    return db().sql(f"""select cusip, replace(replace(ticker,'.',''),'-','') as key, cik, first_seen f, last_seen l
                        from '{B}secmaster/data/cusip_map/*.parquet'""").df()


def our_ciks():
    return db().sql(f"select distinct symbol, cik from '{H}stock_sec_filing.parquet'").df().merge(
        pd.DataFrame({"symbol": SYM, "n": range(len(SYM))}))[["n", "cik"]]


def compare(x):
    """log(implied price / panel price on that day)."""
    i = last_session(x.q)
    return np.log(x.ip.to_numpy() / raw_close(x.n.to_numpy(), i))


def candidates():
    """CUSIPs that may be a panel stock: same ticker at some time, same CIK, or the same price path."""
    m, key = cusip_map(), pd.DataFrame({"n": range(len(SYM)), "key": np.char.replace(SYM, "-", "")})
    c = pd.concat([m.merge(key)[["cusip", "n"]].assign(how="ticker"),
                   m.merge(our_ciks())[["cusip", "n"]].assign(how="cik")]).drop_duplicates(["cusip", "n"])
    p = prices()
    x = p.merge(c)
    have = x[np.abs(compare(x)) < .03][["n", "q"]].drop_duplicates()
    big, add = p[p.nm >= 20], []
    for q, g in big.groupby("q"):                    # predecessors under another ticker and CIK (HFC -> DINO)
        i = last_session(np.array([q]))[0]
        n = np.setdiff1d(np.flatnonzero(np.isfinite(C[i])), have.n[have.q == q])
        lp, g = np.log(raw_close(n, np.full(len(n), i))), g.sort_values("ip")
        v = np.log(g.ip.to_numpy())
        for a, lo, hi in zip(n, np.searchsorted(v, lp - .003), np.searchsorted(v, lp + .003)):
            add += [(cu, a, q, lv) for cu, lv in zip(g.cusip.to_numpy()[lo:hi], v[lo:hi])]
    a = pd.DataFrame(add, columns=["cusip", "n", "q", "v"]).groupby(["cusip", "n"]).agg(
        count=("q", "count"), min=("q", "min"), max=("q", "max"), sd=("v", "std")).reset_index()
    a = a[(a["count"] >= 4) & (a.sd > .05)].merge(big[["cusip", "q"]])       # a flat price (a SPAC at $10) proves nothing
    a = a[a.q.between(a["min"], a["max"])].groupby(["cusip", "n", "count"]).size().rename("seen").reset_index()
    a = a[a["count"] >= .8 * a.seen]
    return pd.concat([c, a[["cusip", "n"]].assign(how="price")]).drop_duplicates(["cusip", "n"])


def bridge():
    """CUSIP -> panel stock, per quarter end, proved by price: managers' value / shares must equal our close."""
    x = prices().merge(pd.read_parquet(W + "cand.parquet"))
    x["lr"] = compare(x)
    x["a"] = x.lr.abs()
    t = cusip_map().merge(pd.DataFrame({"n": range(len(SYM)), "key": np.char.replace(SYM, "-", "")}))
    x = x.merge(t.groupby(["cusip", "n"]).agg(f=("f", "min"), l=("l", "max")).reset_index(), how="left")
    slack = pd.Timedelta(days=100)
    x["now"] = (x.q >= x.f - slack) & (x.q <= x.l + slack)          # carried today's ticker at the time
    ok = x[x.a < .03]
    ok = ok[ok.a <= ok.groupby(["n", "q"]).a.transform("min") + .003]            # the right share class
    ok = ok[ok.a <= ok.groupby(["cusip", "q"]).a.transform("min") + .003]
    # the stock's own CUSIP first; a second one only if it is the same security before or after a CUSIP change,
    # not another share class that traded at the same time and happened to close at the same price (Z and ZG)
    life = cusip_map().groupby("cusip").agg(born=("f", "min"), died=("l", "max")).reset_index()
    ok = ok.merge(life, how="left").assign(bin=lambda d: (d.a / .0005).round())
    ok = ok.sort_values(["now", "bin", "nm"], ascending=[False, True, False])
    g = ok.groupby(["n", "q"])
    shared = np.minimum(ok.died, g.died.transform("first")) - np.maximum(ok.born, g.born.transform("first"))
    ok = ok[(g.cumcount() == 0) | ~(shared > slack)]
    # Yahoo's price history is off by a constant for a few stocks (MNST, IP, TRI): accept ticker + CIK instead
    rest = x[x.now & (x.nm >= 50) & np.isfinite(x.lr)].merge(ok[["n", "q"]].drop_duplicates(), how="left", indicator=True)
    rest = rest[rest._merge == "left_only"].merge(cusip_map().merge(our_ciks())[["cusip", "n"]].drop_duplicates())
    rest = rest.sort_values("nm").drop_duplicates(["n", "q"], keep="last")
    b = pd.concat([ok.assign(proof="price"), rest.assign(proof="ticker+cik")])
    b[["cusip", "n", "q", "ip", "nm", "lr", "how", "proof"]].to_parquet(W + "bridge.parquet")
    print("bridge", len(b), b.proof.value_counts().to_dict(), b.how.value_counts().to_dict())


def ticker_lookup(tick, day):
    """Which panel stock a ticker meant on a day, through the CUSIP that carried it then. Returns rows (i, n): input
    position and panel column. Two columns when the panel holds one security twice (FI and FISV); none if unknown."""
    b = pd.read_parquet(W + "bridge.parquet").groupby(["cusip", "n"]).q.agg(["min", "max"]).reset_index()
    t = cusip_map().merge(b)
    wide, near = pd.Timedelta(days=130), pd.Timedelta(days=60)
    t["lo"], t["hi"] = np.maximum(t.f - near, t["min"] - wide), np.minimum(t.l + near, t["max"] + wide)
    q = pd.DataFrame({"key": pd.Series(tick).str.replace(r"[.\-]", "", regex=True), "day": pd.to_datetime(pd.Series(day))})
    u = q.drop_duplicates().merge(t, on="key")
    u = u[(u.day >= u.lo) & (u.day <= u.hi)]
    u["same"] = np.char.replace(SYM, "-", "")[u.n.to_numpy(int)] == u.key
    u = u.sort_values(["same", "l"], ascending=False)
    u = u[u.cusip == u.groupby(["key", "day"]).cusip.transform("first")].drop_duplicates(["key", "day", "n"])
    return q.assign(i=range(len(q))).merge(u[["key", "day", "n"]])[["i", "n"]].sort_values(["i", "n"])


# ---------------------------------------------------------------- (1) institutions
def holders(until=None, only=None):
    c, b, rows = db(), pd.read_parquet(W + "bridge.parquet"), []
    main = b.drop_duplicates(["n", "q"]).set_index(["n", "q"]).cusip.str[:6].to_dict()      # issuer part of the CUSIP
    broken = []
    for q in pd.date_range("2013-09-30", "2026-09-30", freq="QE"):
        p = q - pd.offsets.QuarterEnd(1)
        s = np.searchsorted(D, np.datetime64(q, "D") + np.timedelta64(45, "D")) + 1     # session after the deadline
        if s + 1 >= len(D):
            break
        if only is not None and s != only:
            continue
        cut = str(CUTOFF[s + 1]) if until is None else min(str(CUTOFF[s + 1]), until)
        yrs = range(p.year, D[s + 1].astype(object).year + 1)
        pos, rep = ([f"{W}pos/{k}{y}.parquet" for y in yrs] for k in ("p", "rep"))
        two = f"q in ('{q:%Y-%m-%d}','{p:%Y-%m-%d}') and kd <= '{cut} {NY}'::timestamptz"
        rp = c.sql(f"select m from read_parquet({rep}) where {two} group by m having count(distinct q)=2").df()
        br = b[b.q.isin([q, p])][["cusip", "q", "n"]]
        c.register("rp", rp); c.register("br", br)
        h = c.sql(f"""with last as (select m, q, cusip, arg_max(up, (rev, kd)) up, arg_max(sh, (rev, kd)) sh,
                        arg_max(vf, (rev, kd)) vf from read_parquet({pos}) where {two} and m in (select m from rp) group by 1,2,3)
                      select m, n, coalesce(sum(sh) filter (where l.q='{q:%Y-%m-%d}'),0) cur,
                        coalesce(sum(sh) filter (where l.q='{p:%Y-%m-%d}'),0) prev, bool_or(vf) vf
                      from last l join br on l.cusip=br.cusip and l.q=br.q::date where up and sh>0 group by 1,2""").df()
        both = h.n.isin(br.n[br.q == q]) & h.n.isin(br.n[br.q == p])      # the stock is identified in both quarters
        for n, g in h[both].groupby("n"):
            cur, prev = g.cur.to_numpy(), g.prev.to_numpy()
            k = (cur > 0) & (prev > 0)
            if main[n, q] != main[n, p] and k.sum() < .5 * (prev > 0).sum():
                broken.append((SYM[n], str(q.date())))   # the panel's price series jumps to another company (GOLD in 2025)
                continue
            span, r = (np.datetime64(p, "D"), np.datetime64(q, "D")), 1.0
            if k.sum() >= 5:                         # holders who stayed tell whether a split is in their counts
                med = np.median(np.log(cur[k] / prev[k]))
                r = min((1.0, factor(n, *span, share_only=True), factor(n, *span)), key=lambda v: abs(med - np.log(v)))
            f = ~g.vf.to_numpy()                     # share counts on lines the source could not reconcile are left out
            new, out = int(((cur > 0) & (prev == 0)).sum()), int(((cur == 0) & (prev > 0)).sum())
            base = prev[f].sum() * r
            rows.append((n, s, (new - out) / len(rp), (cur[f].sum() - base) / base if base > 0 else np.nan,
                         new - out, q, len(rp), int((cur > 0).sum()), int((prev > 0).sum()), new, out, r))
        print(q.date(), "s", D[s], "managers in both", len(rp), "stocks", int(h[both].n.nunique()), flush=True)
    print("identity breaks left out:", broken)
    d = pd.DataFrame(rows, columns="n s breadth_change inst_share_change n_new_minus_exits q both cur prev new exits split".split())
    return save(d, ["breadth_change", "inst_share_change", "n_new_minus_exits"], "holders", until)


# ---------------------------------------------------------------- (2) Congress
def congress_trades():
    t = db().sql(f"""select coalesce(bioguide_id, member_name) who, ticker, transaction_type like 'sale%' sale, owner,
            transaction_date td, min_amount_usd lo, max_amount_usd hi, filing_date fd, filing_id, id, chamber
        from read_parquet('{B}congress/data/trades/*.parquet', union_by_name=true)
        where source_form='ptr' and asset_category='stock' and not coalesce(is_option,false) and ticker is not null
          and (transaction_type='purchase' or transaction_type like 'sale%') order by fd, filing_id, id""").df()
    key = ["who", "ticker", "sale", "owner", "td", "lo"]           # an amended report repeats its trades: keep the first
    t = t[t.filing_id == t.groupby(key, dropna=False).filing_id.transform("first")].copy()
    t["usd"] = np.where(t.hi.isna(), t.lo, (t.lo + t.hi) / 2)
    m = ticker_lookup(t.ticker.to_numpy(), t.fd.to_numpy())
    t = t.iloc[m.i].assign(n=m.n.to_numpy())
    # Filing days carry no clock time, and the House site shows a report up to a business day later:
    # usable at the open of the second session after the filing day
    t["s"] = last_session(t.fd) + 1
    return t


def congress(until=None):
    t = congress_trades()
    t = t[t.s < len(D) - 1]
    if until is not None:
        t = t[D[t.s.to_numpy()] <= np.datetime64(until[:10])]
    t["sg"] = np.where(t.sale, -1.0, 1.0) * t.usd.fillna(1)
    rows = []
    for n, g in t.groupby("n"):
        s, who, sg = g.s.to_numpy(), pd.factorize(g.who)[0], g.sg.to_numpy()
        leave = np.searchsorted(DAY, DAY[s] + 90)                  # first session on which the trade is 90 days old
        last = len(D) - 2 if until is None else last_session([until[:10]])[0]
        prev = 0
        for k in np.unique(np.r_[s, leave[leave <= last]]):
            w = (s <= k) & (k < leave)
            net = int(np.sign(np.bincount(who[w], sg[w])).sum()) if w.any() else 0
            today = g[s == k]
            if len(today):
                buy, sell = (today.usd[today.sale == v].sum(min_count=1) if (today.sale == v).any() else 0. for v in (False, True))
                rows.append((n, k, buy, sell, net))
            elif net != prev:
                rows.append((n, k, np.nan, np.nan, net))
            prev = net
    d = pd.DataFrame(rows, columns=["n", "s", "cong_buy_usd", "cong_sell_usd", "cong_net_members_90d"])
    return save(d, ["cong_buy_usd", "cong_sell_usd", "cong_net_members_90d"], "congress", until)


# ---------------------------------------------------------------- (3) analyst surprises
def releases():
    """One row per company and release, with the time it became public."""
    e = db().sql(f"""select replace(ticker,'.','-') t, date_pub::date d, any_value(actual_earning_result) act,
        any_value(estimated_earning) est from '{B}surprise/*.parquet' where date_pub is not null and eps_surprise is not null
        group by 1,2""").df()
    e["d"] = e.d.to_numpy("datetime64[D]")
    m = ticker_lookup(e.t.to_numpy(), np.full(len(e), np.datetime64("2024-09-30")))           # the file uses 2024 tickers
    e = e.iloc[m.i].assign(n=m.n.to_numpy()).drop_duplicates(["n", "d"]).reset_index(drop=True)
    k = db().sql(f"""select distinct cik, ticker, announced_at::timestamp ts from '{B}ecal/data/announcements/*.parquet'
        where items like '%2.02%' and announced_at >= '2016-11-01'""").df()
    a = k.merge(our_ciks())[["n", "ts"]]
    m = ticker_lookup(k.ticker.fillna("?").to_numpy(), k.ts.dt.normalize().to_numpy())
    a = pd.concat([a, k.iloc[m.i].assign(n=m.n.to_numpy())[["n", "ts"]]]).drop_duplicates()
    x = e[["n", "d"]].merge(a)
    x["lag"] = (x.ts.dt.normalize() - pd.to_datetime(x.d)).dt.days
    same = x[x.lag == 0].groupby(["n", "d"]).ts.min().rename("same")
    later = x[x.lag.between(1, 4)].groupby(["n", "d"]).ts.min().rename("later")
    e = e.join(same, on=["n", "d"]).join(later, on=["n", "d"])
    eod = pd.to_datetime(e.d) + pd.Timedelta(hours=23, minutes=59)
    # the 8-K on the release day gives the clock time; without one wait for the day to end, or for a later 8-K
    e["ts"], e["timed"] = e.same.fillna(e.later).fillna(eod), np.where(e.same.notna(), "same day", np.where(e.later.notna(), "later 8-K", "day only"))
    return e


def split_basis(e):
    """The file is adjusted for splits up to some day in 2024. Undo that, and repair estimates left unadjusted."""
    eps = db().sql(f"select symbol, report_date::date rd, eps from '{H}stock_tailing_eps.parquet' where eps<>0").df().dropna()
    eps["rd"] = eps.rd.astype("datetime64[ns]")
    e = e.assign(symbol=SYM[e.n.to_numpy()], dt=e.d.astype("datetime64[ns]")).sort_values("dt")
    e = pd.merge_asof(e, eps.sort_values("rd"), left_on="dt", right_on="rd", by="symbol", allow_exact_matches=False, tolerance=pd.Timedelta(days=100))
    applied = {}
    for _, v in SP[SP.share & (SP.sd >= np.datetime64("2016-12-01"))].iterrows():
        g = e[(e.symbol == v.symbol) & (e.dt < pd.Timestamp(v.sd)) & (e.act * e.eps > 0)]
        on = v.sd <= np.datetime64("2024-10-04")
        if on and v.sd >= np.datetime64("2024-05-01") and len(g) >= 4:       # near the vintage: compare with our EPS
            left = np.log((g.act / g.eps).median() / factor(np.flatnonzero(SYM == v.symbol)[0], v.sd, None, True)) / np.log(v.r)
            on = not .5 < left < 1.5
        applied[(v.symbol, v.sd)] = on
    keys = {}
    for (sy, sd), on in applied.items():
        if on:
            keys.setdefault(sy, []).append((np.datetime64(sd, "D"), SP.r[(SP.symbol == sy) & (SP.sd == sd)].iloc[0]))
    e["r"] = [np.prod([r for sd, r in keys.get(sy, []) if sd > d] or [1.0]) for sy, d in zip(e.symbol, e.d.to_numpy("datetime64[D]"))]
    lr = np.log(e.r)
    k = np.where((np.abs(lr) >= np.log(1.4)) & (e.est * e.act > 0), np.log((e.est / e.act).where(e.est * e.act > 0)) / lr.replace(0, np.nan), np.nan)
    e["est_raw_in_file"] = (k > .7) & (k < 1.3)                    # the estimate missed the split the actual got
    e["act0"], e["est0"] = e.act * e.r, np.where(e.est_raw_in_file, e.est, e.est * e.r)
    return e


def surprise(until=None):
    e = split_basis(releases())
    e["s"] = session_of(e.ts)
    if until is not None:
        e = e[e.ts <= pd.Timestamp(until)]
    e = e[(e.s >= 0) & (e.s < len(D) - 1)].copy()
    day = e.d.to_numpy("datetime64[D]")
    # last close before the release: that day's close only if the 8-K came at 16:00 or later
    late = (e.timed == "same day") & (e.ts.dt.hour >= 16)
    i = np.where(late, last_session(day), last_session(day - np.timedelta64(1, "D")))
    b = pd.read_parquet(W + "bridge.parquet").drop_duplicates(["n", "q"])[["n", "q", "lr"]]
    fix = pd.merge_asof(pd.DataFrame({"n": e.n.to_numpy(), "q": D[i].astype("datetime64[ns]"), "o": range(len(e))}).sort_values("q"),
                        b.assign(q=b.q.astype("datetime64[ns]")).sort_values("q"), on="q", by="n").sort_values("o").lr.to_numpy()
    e["price"] = raw_close(e.n.to_numpy(), i) * np.exp(np.where(np.abs(fix) > .03, fix, 0.0))     # Yahoo's constant error
    unit = np.maximum(e.act0.abs(), e.est0.abs()) > 3 * e.price       # 999.0, or an estimate in yen for a dollar ADR
    e["analyst_sue"] = ((e.act0 - e.est0) / e.price).mask(unit)
    e["surprise_pct"] = ((e.act0 - e.est0) / e.est0.abs()).mask(unit | (e.est0 == 0))
    e = e.sort_values(["n", "s", "d"]).drop_duplicates(["n", "s"], keep="last")
    return save(e, ["analyst_sue", "surprise_pct"], "analyst_surprise", until)


# ---------------------------------------------------------------- output
def save(d, cols, name, until):
    d = d[M[d.s.to_numpy(int), d.n.to_numpy(int)]].copy()
    d["symbol"] = SYM[d.n.to_numpy(int)]
    d = d.sort_values(["s", "n"]).reset_index(drop=True)
    assert not d.duplicated(["n", "s"]).any()
    o = d[["n", "symbol", "s", *cols]].astype({"n": int, "s": int, **{c: float for c in cols}})
    if until is None:
        d.to_parquet(f"{W}{name}_detail.parquet")
        o.to_parquet(f"{OUT}{name}.parquet", index=False)
        print(name, len(o), "rows", o.n.nunique(), "stocks", D[o.s.min()], D[o.s.max()])
    return o


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for step in ["extract", "bridge", "holders", "congress", "surprise"] if sys.argv[1] == "all" else sys.argv[1:]:
        globals()[step]()
