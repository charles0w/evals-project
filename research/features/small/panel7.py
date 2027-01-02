"""Batch 7: the price panel of the stocks ranked 1,001 to 3,000 by the dollar volume of the year before.

One command rebuilds everything:  OMP_NUM_THREADS=2 SIGNAL_WORK=<root> python3 -I panel7.py

Modelled on signals/panel.py (source, dates, ranking, arrays, dtypes) and signals/panel2.py (repairs), with the
dividend clean-up of features/build_prices.py. Every repair is a rule, and every change is a row in changes.csv.

What each rule looks at:
  rank, $1m, pinned shell   the year before only
  spike                     up to 5 sessions ahead (this is the rule of the protocol page)
  split                     a listed split and the jump beside it, 5 sessions either way (also from the page)
  no trade, odd open, break the day itself and earlier days
Nothing here reads a signal, and no rule depends on what a stock earned after it was picked.

Writes  <root>/bt/panel.npz and <root>/b6/panel/panel.npz   (the same repaired panel, two separate files)
        here: changes.csv, breaks.csv, members.csv, splits_clean.parquet, hfclean/ (raw tables with the clean split list)
"""
import os
import re
import resource
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

S = Path(os.environ["SIGNAL_WORK"])
HF, HERE = S / "hfdata", S / "b6/work/panel"
REPO = Path(os.environ.get("SIGNAL_REPO", Path(__file__).resolve().parents[2]))       # .../research
OLD = S.parent / "b6/panel/panel.npz"                     # batch 6, read only for its list of sessions
FIRST_DAY, LO, HI, FLOOR = "2004-01-01", 1000, 3000, 1e6
UP, DOWN, TOL = 1.6, 0.6, np.log(1.25)                    # the page: a jump is +60% or -40%, a match is within 25%
LOG, T0 = [], time.time()

# ---- single faults that no rule catches. Added by the panel check, from prices on the day, insider prices and the cent grid; no signal was opened. ----
# Reverse splits the source does not list although its prices carry them: before the day every price is a whole number of ratio x tick, after it not.
UNLISTED = {"APTOF": ("2023-06-06", "1:15"), "LADX": ("2023-05-17", "1:100"), "ABTS": ("2025-03-10", "1:15"), "SSM": ("2025-01-06", "1:75")}
BLANK = {"GORO": ("2011-04-06", "2100-01-01", "another share from here on: volume falls to 1% and insiders report 2 to 12 times less or more than the price"),
         "LILA": ("2018-01-03", "2018-01-03", "one wrong day: -22% and back, LILAK +1%")}
# The price falls because something was paid out (or bonus shares were issued) that the source does not have. The return of that day is set to zero.
PAID = {("IDT", "2016-06-02"): "Zedge shares paid out", ("WIT", "2019-03-15"): "bonus shares 1 for 3", ("SKM", "2021-12-27"): "change of unit after the SK Square break-up",
        ("LBTYA", "2024-11-13"): "Sunrise shares paid out", ("LBTYK", "2024-11-13"): "Sunrise shares paid out", ("CMRE", "2025-05-07"): "Costamare Bulkers shares paid out",
        ("SITC", "2025-09-02"): "special dividend missing"}


def say(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def log(rule, symbol, date, days=1, member_days=0, factor=np.nan, before=np.nan, after=np.nan, note=""):
    LOG.append((rule, symbol, str(date), int(days), int(member_days), factor, before, after, note))


# ---- layout and raw data ----
def layout():
    for d in ("bt", "b6/features", "b6/panel", "b6/work/panel"):
        (S / d).mkdir(parents=True, exist_ok=True)
    for link, to in ((S / "hfdata", S.parent / "hfdata"), (S / "b6/data", S.parent / "b6/data")):
        if not link.exists():
            link.symlink_to(to)


def read(con, dates):
    px = f"""select symbol, cast(report_date as date) d, open::double o, close::double c, high::double h, low::double l,
             volume::double v from '{HF / 'stock_prices.parquet'}' where report_date >= '{FIRST_DAY}' and close > 0 and open > 0"""
    # Exactly the ranking of panel.py: no funds (no EPS history), at least 200 days, median daily dollar volume.
    con.sql(f"""create temp table liq as
        with m as (select symbol, year(d) y, median(c*v) dv, count(*) n from ({px}) group by all)
        select symbol, y + 1 y, dv, row_number() over (partition by y order by dv desc, symbol) r from m where n >= 200
        and symbol in (select distinct symbol from '{HF / 'stock_tailing_eps.parquet'}')""")
    liq = con.sql(f"select * from liq where r <= {HI} and (r <= {LO} or dv >= {FLOOR}) order by y, r").df()
    sy = np.array(sorted(set(liq.symbol) | {"SPY"}))
    con.register("sid", pd.DataFrame({"symbol": sy, "n": np.arange(len(sy), dtype=np.int32)}))
    con.register("did", pd.DataFrame({"d": dates.astype("datetime64[us]"), "t": np.arange(len(dates), dtype=np.int32)}))
    a = con.sql(f"""select did.t, sid.n, o::float o, c::float c, h::float h, l::float l, v::float v from ({px}) p
                    join sid using(symbol) join did on did.d = p.d""").fetchnumpy()
    M = {}
    for k in "ochlv":
        x = np.full((len(dates), len(sy)), np.nan, np.float32)
        x[a["t"], a["n"]] = a.pop(k)
        M[k.upper()] = x
    return sy, M, liq


def read_splits(sy, extra=()):
    sp = pd.read_parquet(HF / "stock_split_events.parquet")
    f = sp.split_factor.str.split(":", expand=True).astype(float)
    sp = sp.assign(f=f[0] / f[1], d=pd.to_datetime(sp.report_date))
    sp = sp[np.isfinite(sp.f) & (sp.f > 0)].sort_values(["symbol", "d"]).reset_index(drop=True)
    # The same split listed twice within 30 days (WLFC 20 and 21 July 2026, RUSHA 11 August and 1 September 2026) is one split.
    g = sp.groupby("symbol")
    twice = ((sp.d - g.d.shift()).dt.days <= 30) & (np.abs(np.log(sp.f / g.f.shift())) < 1e-6)
    inside = sp.symbol.isin(sy)
    for r in sp[twice & inside].itertuples():
        log("split listed twice", r.symbol, r.report_date, factor=r.f, note="second listing dropped from splits_clean.parquet, prices untouched by this row")
    sp["double"] = twice.shift(-1, fill_value=False)
    add = pd.DataFrame([(s, d, r) for s, (d, r) in UNLISTED.items() if inside[sp.symbol == s].any() or s in set(sy)], columns=["symbol", "report_date", "split_factor"])
    add = add.assign(f=[float(a) / float(b) for a, b in add.split_factor.str.split(":")], d=pd.to_datetime(add.report_date), double=False)
    for r in add.itertuples():
        log("split the source does not list", r.symbol, r.report_date, factor=r.f, note="added to splits_clean.parquet, prices untouched")
    return pd.concat([sp[~twice], add]).sort_values(["symbol", "d"]).reset_index(drop=True)


# ---- repairs on prices ----
def before(x):
    """The last finite value of each column before each session, and how many sessions back it was."""
    T, N = x.shape
    at = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(T, dtype=np.int32)[:, None], -1), 0)
    at = np.vstack([np.full((1, N), -1, np.int32), at[:-1]])
    return np.where(at >= 0, np.take_along_axis(x, np.maximum(at, 0), 0), np.nan), np.where(at >= 0, np.arange(T)[:, None] - at, 0)


def no_trade(M, sy, member, D):
    """No volume and no range: nobody traded, the price is an old one. Such a day is blanked."""
    bad = (M["V"] == 0) & (M["H"] == M["L"])
    bad[:, sy == "SPY"] = False
    for n in np.where(bad.any(0))[0]:
        t = np.where(bad[:, n])[0]
        log("no trade that day", sy[n], D[t[0]], len(t), member[t, n].sum(), note=f"blanked, last one {D[t[-1]]}")
    for a in M.values():
        a[bad] = np.nan


def splits(M, sp, sy, member, D):
    """A jump that matches a listed split within 25%, within 5 sessions of its date. Three forms:
      slip     the scale is wrong for 1 to 5 days and then jumps back (opposite jump, within a factor of 2): those days are rescaled
      missed   the price jumps by 1/f: earlier prices were never adjusted, so they are now
      twice    the price jumps by f: earlier prices were adjusted once too often, so one adjustment is undone
    The open must show the jump too (within 50%): HOLO rose 12-fold during the day on 7 February 2024, three days after a 1:10 split.
    Returns the listings that were only ever in the prices by mistake ("twice", listed once): they must not be used for the price as traded."""
    col, T, done, never = {s: i for i, s in enumerate(sy)}, len(D), set(), []
    for k, s, d, f in zip(sp.index, sp.symbol, sp.d.to_numpy("datetime64[D]"), sp.f):
        if s not in col or d < D[0] - np.timedelta64(9, "D") or d > D[-1]:
            continue
        n, t0 = col[s], int(np.searchsorted(D, d))
        c, o = M["C"][:, n], M["O"][:, n]

        def jumps():
            a, b = max(t0 - 11, 0), min(t0 + 12, T)
            i = np.where(np.isfinite(c[a:b]))[0] + a
            if len(i) < 2:
                return []
            r, ro = np.log(c[i[1:]].astype(float) / c[i[:-1]]), np.log(o[i[1:]].astype(float) / c[i[:-1]])
            return [(int(t), x, y) for t, x, y in zip(i[1:], r, ro) if x > np.log(UP) or x < np.log(DOWN)]

        J, lf = jumps(), np.log(f)
        hit = [(t, x, w) for t, x, y in J if abs(t - t0) <= 5 and (n, t) not in done for w in (-1, 1)
               if abs(x - w * lf) <= TOL + 1e-4 and abs(y - w * lf) <= np.log(1.5)]
        if not hit:
            continue
        t, x, w = min(hit, key=lambda h: (abs(h[1] - h[2] * lf), abs(h[0] - t0)))
        back = [u for u, y, _ in J if 0 < abs(u - t) <= 5 and abs(y + w * lf) <= np.log(2)]
        if back:
            u = min(back, key=lambda u: abs(u - t))
            a, b = sorted((t, u))
            g = np.exp(-w * lf) if t < u else np.exp(w * lf)          # undo the first jump of the two
            rule, part = "split, scale wrong for some days", slice(a, b)
        else:
            a, b, g = 0, t, np.exp(w * lf)                            # bring everything before the jump to the later scale
            rule, part = ("split the price missed" if w < 0 else "split applied once too often"), slice(0, t)
        was = float(c[t] / before(c[:, None])[0][t, 0])
        for q in "OCHL":
            M[q][part, n] *= g
        M["V"][part, n] /= g                                          # dollar volume stays as the source has it
        now = float(c[t] / before(c[:, None])[0][t, 0])
        done |= {(n, t)} | ({(n, u)} if back else set())
        log(rule, s, D[t], np.isfinite(c[part]).sum(), member[part, n].sum() if back else member[t, n], g, was, now, f"listed {d}, factor {f:.4g}")
        if w > 0 and not back and not sp.double[k]:
            never.append(k)
    return never


def small_splits(M, sp, sy, member, D, cash):
    """Listed splits of 10% to 60% move the price too little for the rule above (BF-A 2018: +33%, BF-B 0%). Only on the listed day itself: close and open
    both jump by the factor, within a fifth of it, with no more than 3 times the usual shares, or the jump is undone within 5 sessions (KRNY 2015).
    Not when a cash payout of that day explains the fall (IHG 2016 paid $6.33 and merged shares at the same time)."""
    col, never = {s: i for i, s in enumerate(sy)}, []
    for k, s, d, f in zip(sp.index, sp.symbol, sp.d.to_numpy("datetime64[D]"), sp.f):
        lf = np.log(f)
        if s not in col or not np.log(1.1) - 1e-9 <= abs(lf) < np.log(1.6) or d <= D[0] or d not in D[max(np.searchsorted(D, d), 0):][:1]:
            continue
        n, t = col[s], int(np.searchsorted(D, d))
        c, o, v, tol = M["C"][:, n], M["O"][:, n], M["V"][max(t - 20, 0):t, n], max(.03, abs(lf) / 5)
        if not (np.isfinite(c[t]) and np.isfinite(c[t - 1]) and np.isfinite(o[t])):
            continue
        x, y = np.log(float(c[t]) / c[t - 1]), np.log(float(o[t]) / c[t - 1])
        w = next((w for w in (1, -1) if abs(x - w * lf) <= tol and abs(y - w * lf) <= tol), 0)
        if not w or cash.get((s, str(d)), 0) / c[t - 1] > .03:
            continue
        r = np.log(c[t + 1:t + 6].astype(float) / c[t:t + 5][:len(c[t + 1:t + 6])])
        back = np.where(np.abs(r + w * lf) <= tol)[0]
        if len(back):
            rule, part, g = "small split, scale wrong for some days", slice(t, t + 1 + int(back[0])), np.exp(-w * lf)
        elif M["V"][t, n] <= 3 * np.nanmedian(v):
            rule, part, g = ("small split the price missed" if w < 0 else "small split applied once too often"), slice(0, t), np.exp(w * lf)
            if w > 0:
                never.append(k)
        else:
            continue
        for q in "OCHL":
            M[q][part, n] *= g
        M["V"][part, n] /= g
        log(rule, s, D[t], np.isfinite(c[part]).sum(), member[part, n].sum() if len(back) else member[t, n], g, np.exp(x), np.exp(x) * (g if len(back) else 1 / g), f"listed {d}, factor {f:.4g}")
    return never


def later_factor(sp, s, D):
    """Product of all listed splits after each session: price as traded = price x this."""
    F = np.ones(len(D))
    for d, f in zip(sp.d[sp.symbol == s].to_numpy("datetime64[D]"), sp.f[sp.symbol == s]):
        F[:np.searchsorted(D, d)] *= f
    return F


def half_adjusted(M, sp, sy, member, D):
    """The source adjusted the prices for a split only back to some earlier day (SKIN: split October 2026, prices adjusted from January 2026).
    There the price jumps by 1/f for good, close and open, on no more shares than usual, within 390 sessions before the listed day, and the prices before
    are plain cents but not multiples of 1/f cents, so they were never adjusted. They are brought to the later scale."""
    col = {s: i for i, s in enumerate(sy)}
    grid = lambda v, u: np.mean(np.abs(v / u - np.round(v / u)) < .02) if len(v) >= 100 else np.nan
    for s, d, f in zip(sp.symbol, sp.d.to_numpy("datetime64[D]"), sp.f):
        if s not in col or f > .5 or d <= D[0]:
            continue
        n, t0 = col[s], int(np.searchsorted(D, d))
        c, o, v = M["C"][:, n].astype(float), M["O"][:, n].astype(float), M["V"][:, n]
        i = np.where(np.isfinite(c[:max(t0 - 5, 0)]))[0]
        i = i[i >= t0 - 391]
        for a, t in zip(i[:-1], i[1:]):
            if abs(np.log(c[t] / c[a] * f)) > TOL or not abs(np.log(o[t] / c[a] * f)) <= np.log(1.5) or v[t] > np.nan_to_num(np.nanmedian(v[max(t - 20, 0):t])) if np.isfinite(v[max(t - 20, 0):t]).any() else True:
                continue
            if abs(np.log(np.nanmedian(c[t + 1:t + 6]) / c[t])) > np.log(1.4):
                continue
            w = slice(max(t - 750, 0), t)
            x = (np.stack([M[q][w, n] for q in "OHLC"]).astype(float) * (later_factor(sp, s, D)[w] / f)).ravel()
            x = x[np.isfinite(x) & (x >= 1)]
            if grid(x, .01) > .7 and grid(x, .01 / f) < .5:
                for q in "OCHL":
                    M[q][:t, n] /= f
                M["V"][:t, n] *= f
                log("split adjusted only from a later day", s, D[t], np.isfinite(c[:t]).sum(), member[t, n], 1 / f, c[t] / c[a], c[t] / c[a] * f, f"listed {d}, factor {f:.4g}")
                break


def never_happened(M, sp, sy, D):
    """A listed split that is not in the prices cannot be seen in the prices, but insiders show it: over the 900 days before, what they report to have paid or
    received (Form 4, at least 5 days) is the panel price WITHOUT the split, within 5% in the middle and within 10% on 80% of the days.
    RGR, ADPT, FULC, and OSG, which got the split of the company that had the ticker before. Only the list of splits changes, no price. Identity of units only:
    each reported price is compared with the same day's close."""
    con = duckdb.connect()
    con.sql("set threads=2; set memory_limit='2GB'; set enable_progress_bar=false")
    con.register("sid", pd.DataFrame({"symbol": sy}))
    q = con.sql(f"""with k as (select distinct symbol, cik::bigint cik from '{HF / 'stock_sec_filing.parquet'}' join sid using(symbol))
        select symbol, tdate::date d, median(price) price from '{S.parent / 'b6/work/insider/trades.parquet'}' t join k on k.cik = t.cik::bigint
        where price > 0 and tdate is not null and not regexp_matches(upper(coalesce(security_title, '')), 'PREFER|PFD|NOTES?\\b|DEBENT|BONDS?\\b|WARRANT|UNIT') group by all""").df()
    con.close()
    day = q.d.to_numpy("datetime64[D]")
    q["t"] = np.minimum(np.searchsorted(D, day), len(D) - 1)
    q = q[D[q.t] == day]
    col, out, by = {s: i for i, s in enumerate(sy)}, [], dict(list(q.groupby("symbol")))
    for s, g in sp[sp.symbol.isin(list(by))].groupby("symbol"):
        left, x = sp[sp.symbol == s], by[s]
        c = M["C"][x.t.to_numpy(), col[s]].astype(float)
        for k in g.index[::-1]:
            d, f = g.d[k], g.f[k]
            w = ((x.d < d) & (x.d > d - pd.Timedelta(days=900))).to_numpy() & np.isfinite(c)
            if abs(np.log(f)) < np.log(1.2) or w.sum() < 5:
                continue
            e = np.log(x.price.to_numpy()[w] / (c[w] * later_factor(left, s, D)[x.t.to_numpy()[w]] / f))
            if abs(np.median(e)) <= .05 and np.mean(np.abs(e) <= .1) >= .8:
                out.append(k)
                left = left.drop(k)
                log("listed split that never happened", s, g.report_date[k], factor=f, note=f"insiders on {int(w.sum())} days paid the panel price without it; dropped from splits_clean.parquet, prices untouched")
    return out


def blank_by_hand(M, sy, member, D):
    for s, (a, b, why) in BLANK.items():
        n, w = np.where(sy == s)[0], (D >= np.datetime64(a)) & (D <= np.datetime64(b))
        if len(n):
            log("blanked by hand", s, a, np.isfinite(M["C"][w, n[0]]).sum(), member[w, n[0]].sum(), note=f"to {min(b, str(D[-1]))}: {why}")
            for x in M.values():
                x[w, n[0]] = np.nan


def spikes(M, sy, member, D):
    """The close moves more than 60% up or 40% down and is back within 10% of the old level within 5 sessions."""
    C = M["C"]
    with np.errstate(invalid="ignore"):
        r = C / before(C)[0]
        cols = np.where(((r > UP) | (r < DOWN)).any(0))[0]
    for n in cols:
        c, old, t = C[:, n], np.nan, 0
        while t < len(c):
            if np.isfinite(c[t]):
                x = c[t] / old
                if x > UP or x < DOWN:
                    back = np.where(np.abs(c[t + 1:t + 6] / old - 1) <= 0.10)[0]
                    if len(back):
                        u = t + 1 + int(back[0])
                        log("spike blanked", sy[n], D[t], np.isfinite(c[t:u]).sum(), member[t:u, n].sum(), np.nan, x, c[u] / old, f"close {old:.4g} -> {c[t]:.4g} -> {c[u]:.4g}")
                        for a in M.values():
                            a[t:u, n] = np.nan
                        t = u
                old = c[t]
            t += 1


def odd_opens(M, sy, member, D):
    """An open more than 3 times, or less than a third of, both the close before and the close of the same day. Only the open is blanked."""
    with np.errstate(invalid="ignore"):
        a, b = M["O"] / before(M["C"])[0], M["O"] / M["C"]
        bad = ((a > 3) & (b > 3)) | ((a < 1 / 3) & (b < 1 / 3))
    for t, n in np.argwhere(bad):
        log("odd open blanked", sy[n], D[t], 1, member[t, n], np.nan, a[t, n], b[t, n], "open / close before, open / same close")
    M["O"][bad] = np.nan


# ---- who is a member ----
def not_common(sy, every, prof):
    """Symbols that are clearly not common shares, by spelling or by what the company says it is."""
    out, text = {}, prof.long_business_summary.fillna("")
    for s in sy:
        t, ind = text.get(s, ""), prof.industry.get(s)
        if re.search(r"-(P.?|WS?|WT.?|UN?|RI?|RT)$", s) or (len(s) == 5 and s[4] in "WRULMNOP" and s[:4] in every):
            out[s] = "warrant, unit, right or preferred share (spelling)"
        elif re.search(r"(?i)\bis an? [^.]{0,60}(closed[- ]end(ed)?|exchange[- ]traded|mutual)\b[^.]{0,40}\bfund", t[:250]) and not re.search(r"(?i)business development|BDC", t):
            out[s] = "fund (company description)"
        elif ind == "Shell Companies" and re.search(r"(?i)blank check|effect(ing)? a merger|special purpose acquisition", t):
            out[s] = "blank check company (company description)"
    return out


def traded(C, sp, sy, D):
    x, col = C.astype(np.float32).copy(), {s: i for i, s in enumerate(sy)}
    for s, d, f in zip(sp.symbol, sp.d.to_numpy("datetime64[D]"), sp.f):
        if s in col:
            x[:np.searchsorted(D, d), col[s]] *= f
    return x


def pinned(M, sp, sy, D, years, liq):
    """A blank check company before its merger sits at the $10 a share it holds in cash. Seen in the year BEFORE only:
    the median close as traded is $9.50 to $11, the middle 90% of closes lie within 12%, a day moves it by less than 0.75%
    (standard deviation), and it paid no dividend."""
    X, out = traded(M["C"], sp, sy, D), []
    dv = pd.read_parquet(HF / "stock_dividend_events.parquet", columns=["symbol", "report_date"])
    paid = set(zip(dv.symbol, dv.report_date.str[:4].astype(int)))
    col = {s: i for i, s in enumerate(sy)}
    for y, g in liq[liq.r > LO].groupby("y"):
        x = X[years == y - 1][:, [col[s] for s in g.symbol]]
        if len(x):
            lo, mid, hi = np.nanpercentile(x, [5, 50, 95], axis=0)
            sd = np.nanstd(x[1:] / x[:-1] - 1, axis=0)
            out += [(s, y, b) for s, a, b, c, d in zip(g.symbol, lo, mid, hi, sd) if 9.5 <= b <= 11 and c / a <= 1.12 and d < .0075 and (s, y - 1) not in paid]
    return out


OTC = re.compile(r"^[A-Z]{4}[FYQD]$")                     # a fifth letter for foreign shares, ADRs, bankrupt companies, fresh reverse splits


def second_lines(uni, prof):
    """Two lines of one company in the same year (an ADR and the share behind it, an old and a new OTC ticker). Same company = same
    description, word for word. OTC lines go when there is a listed line, and of several OTC lines the most traded one stays. Classes A and B stay."""
    t = prof.long_business_summary
    u = uni.assign(text=uni.symbol.map(t[t.str.len() > 100])).dropna(subset=["text"])
    out = []
    for (y, _), g in u.groupby(["y", "text"]):
        otc = g.symbol.map(lambda s: bool(OTC.match(s)))
        if len(g) > 1 and otc.any():
            keep = g[~otc] if (~otc).any() else g.sort_values(["dv", "symbol"], ascending=[False, True]).head(1)
            out += [(s, y, keep.symbol.iloc[0]) for s in g.symbol[otc] if s not in set(keep.symbol)]
    return out


def twins(C, inside, D):
    """Pairs of columns that are the same share under two tickers, each with the months in which they are.
    Found as in panel2.py, twice a year: on more than 90% of 120 days the same daily move, to 0.1 points (moves, not closes, so that a split
    only one of the two knows does not hide them). Then month by month, at least 80% of days: ARMN and ARIS are one share only since July 2025."""
    pairs, T = set(), len(C)
    for s in [*range(300, T, 125), T - 1]:
        w = C[s - 120:s + 1]
        j = np.where(inside[s] & (np.isfinite(w).sum(0) >= 60))[0]
        with np.errstate(invalid="ignore"):
            R = w[1:, j] / w[:-1, j] - 1
        Z = np.where(np.isfinite(R), np.clip(R, -.5, .5), 0)
        Z = Z - Z.mean(0)
        Z /= np.sqrt((Z ** 2).sum(0)) + 1e-9
        for a, b in np.argwhere(np.triu(Z.T @ Z, 1) > 0.9):
            both = np.isfinite(R[:, a]) & np.isfinite(R[:, b])
            if both.sum() >= 40 and (np.abs(R[both, a] - R[both, b]) < .001).mean() > .9:
                pairs.add((int(j[a]), int(j[b])))
    month, out = D.astype("datetime64[M]").astype(int), []
    for a, b in sorted(pairs):
        with np.errstate(invalid="ignore"):
            d = np.abs(C[:, a] / before(C[:, [a]])[0][:, 0] - C[:, b] / before(C[:, [b]])[0][:, 0])
        # half a point here, because the cents of a $1 stock are rounded differently in the two columns (MESA and RJET in April 2020)
        g = pd.DataFrame({"m": month, "has": np.isfinite(d), "same": d < .005}).groupby("m").sum()
        good = g.index[(g.has >= 1) & (g.same >= .8 * g.has)]
        out.append((a, b, np.isin(month, good)))
    return out


def one_each(C, pairs, member, top, sy, D):
    """Of every group of tickers that are one share in a month, the one that trades longest stays. If any of them is in the top 1,000, none is ours."""
    last = np.array([np.where(np.isfinite(c))[0].max(initial=-1) for c in C.T])
    month, lost = D.astype("datetime64[M]").astype(int), {}
    for m in np.unique(month):
        t = np.where(month == m)[0]
        groups = []
        for a, b, same in pairs:
            if same[t[0]] and (member[t][:, [a, b]].any() or top[t][:, [a, b]].any()):
                hit = [g for g in groups if a in g or b in g]
                groups = [g for g in groups if g not in hit] + [set().union({a, b}, *hit)]
        for g in groups:
            g = sorted(g, key=lambda i: (last[i], -i))
            was, big = member[np.ix_(t, g)], top[np.ix_(t, g)].any()
            if not was.any():
                continue
            one = np.zeros_like(was)
            one[:, -1] = was.any(1) & (not big)
            for i, a in enumerate(g):
                k = int(was[:, i].sum() - one[:, i].sum())
                if k:
                    x = lost.setdefault((a, g[-1], big), [D[t[0]], 0, 0])
                    x[1] += len(t)
                    x[2] += k
            member[np.ix_(t, g)] = one
    for (a, b, big), (d, days, k) in sorted(lost.items()):
        what = "moved to" if a != b and not big else "dropped, in the top 1,000 as" if a != b else "taken over from its other ticker" if k < 0 else "dropped, in the top 1,000 under another ticker"
        log("same share under two tickers", sy[a], d, days, k, note=what + (f" {sy[b]}" if a != b else ""))


# ---- total return ----
def total_return(M, sy, D, dv):
    """As in panel.py. dv is the cleaned dividend table; payouts of 50% and more are handled in repair()."""
    div, di, col = np.zeros(M["C"].shape, np.float32), {d: i for i, d in enumerate(D)}, {s: i for i, s in enumerate(sy)}
    for s, d, amt in zip(dv.symbol, dv.d.to_numpy("datetime64[D]"), dv.amount):
        if d in di:
            div[di[d], col[s]] += amt
    prev = before(M["C"].astype(np.float64))[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = div / prev
        g = np.nan_to_num(M["C"] / prev, nan=1.0) + np.where((prev > 0) & (y < 0.5), y, 0.0)
    g = np.where(np.isfinite(g) & (g > 0), g, 1.0)
    trc = np.cumprod(g, axis=0)
    trc[np.isnan(M["C"])] = np.nan
    return trc


def late_payouts(P, dv, sy, member, D):
    """build_prices.repair() handles payouts of 20% and more, but not when the stock has no price on the ex-date or the day before (INDV and ELME 2026). Then the
    payout belongs to the next day with a price, judged as there: the price must have fallen by at least half of it."""
    col, C, at = {s: i for i, s in enumerate(sy)}, P["C"], {d: i for i, d in enumerate(D)}
    for s, d, amt in zip(dv.symbol, dv.d.to_numpy("datetime64[D]"), dv.paid):
        k, n = at.get(d), col[s]
        if not k or (np.isfinite(C[k, n]) and np.isfinite(C[k - 1, n])):
            continue
        a, b = np.where(np.isfinite(C[max(k - 10, 0):k, n]))[0], np.where(np.isfinite(C[k:k + 10, n]))[0]
        if not len(a) or not len(b):
            continue
        a, b = max(k - 10, 0) + a[-1], k + b[0]
        old, now = C[a, n], C[b, n]
        if amt / old >= .2 and now / old < 1 - amt / old / 2:
            x, shown = (now + amt) / old, P["TRC"][b, n] / P["TRC"][a, n]
            for q in ("TRC", "TRO"):
                P[q][b:, n] *= x / shown
            log("big payout on a day without a price", s, D[b], 1, member[b, n], np.nan, shown, x, f"{amt:.4g} a share, ex-date {d}")


def breaks(P, sy, member, D):
    """The price changes its unit and no split is listed (AVNW 2007, WIT 2024), a large part of the company is paid out in shares (ZWS 2021,
    SITC 2024), or another share takes over the ticker (ARIS 2025, WW 2025, LAZR 2026). Seen on the day itself:
      up    more than 90%, the open within 25% of the close, and no more shares traded than usual (median of the 20 sessions before)
      down  more than 45%, the open within 10% of the close, and no more than 1.5 times the usual dollars
      hole  no price for more than 20 sessions, then more than 4 times the old price
    News that moves a price that far brings far more trading. The limits are wide of the crash days of March 2020, which were real.
    The return of that day is unknown and counts as zero. The prices stay as they are."""
    C, O, V, TRC = P["C"], P["O"], P["V"], P["TRC"]
    (pc, gap), (pt, _) = before(C), before(TRC)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = TRC / pt
        big = ((r > UP) | (r < DOWN)) & np.isfinite(r)
    out = []
    for t, n in np.argwhere(big):
        v, x = V[max(t - 20, 0):t, n], float(r[t, n])
        usual = lambda a: np.nan_to_num(np.nanmedian(a)) if np.isfinite(a).any() else 0.0
        flat = abs(np.log(O[t, n] / C[t, n])) if np.isfinite(O[t, n]) else 0.0
        up = x > 1.9 and flat < np.log(1.25) and np.nan_to_num(V[t, n]) <= usual(v)
        down = x < .55 and flat < np.log(1.1) and np.nan_to_num(V[t, n] * C[t, n]) <= 1.5 * usual(v * C[max(t - 20, 0):t, n])
        hole = int(gap[t, n]) if gap[t, n] > 20 else 0
        if (hole and x > 4) or (not hole and (up or down)):
            out.append((int(t), int(n), x, hole))
    for t, n, x, hole in out:
        log("break, return unknown", sy[n], D[t], 1, member[t, n], 1 / x, x, 1.0, f"close {pc[t, n]:.4g} -> {C[t, n]:.4g}" + (f", hole of {hole} sessions" if hole > 20 else ""))
        for k in ("TRC", "TRO"):
            P[k][t:, n] /= x
        if hole > 20:                                       # last year's dollar volume belongs to the old shares
            rest = (D >= D[t]) & (D.astype("datetime64[Y]") == D[t].astype("datetime64[Y]"))
            log("member no more, other shares after a hole", sy[n], D[t], rest.sum(), member[rest, n].sum())
            member[rest, n] = False
    return out


def tolerant(bp, sy):
    """The hand-made lists of build_prices.py name large stocks. Keep only the entries that are in this panel."""
    have = set(sy)
    bp.NOT_A_STOCK = [s for s in bp.NOT_A_STOCK if s in have]
    for k in ("BAD_FROM", "BAD_DAY", "RESTART"):
        setattr(bp, k, {s: d for s, d in getattr(bp, k).items() if s in have})
    return bp


def for_build_prices(bp):
    """What build_prices.py needs as (P, dv), from the finished panel: use this in place of its read_raw() and repair().
    A second repair() would undo two breaks (LENZ 2024, FULC 2026) and shrink the dividends of NFE. Breaks become segment borders, as RESTART is there."""
    sy = np.load(S / "bt/panel.npz", allow_pickle=True)["symbols"]
    P, dv = tolerant(bp, sy).read_raw()
    keep = {k: P[k].astype(float) for k in ("TRC", "TRO")}
    P = bp.repair(P, dv)
    P.update(keep)
    col = {s: i for i, s in enumerate(sy)}
    for s, d in pd.read_csv(HERE / "breaks.csv")[["symbol", "date"]].itertuples(index=False):
        P["seg"][np.searchsorted(P["dates"], np.datetime64(d, "D")):, col[s]] += 1
    R = np.full(P["TRC"].shape, np.nan)
    with np.errstate(invalid="ignore"):
        R[1:] = P["TRC"][1:] / P["TRC"][:-1] - 1
    R[1:][P["seg"][1:] != P["seg"][:-1]] = np.nan
    P["R"] = R
    return P, dv


def main():
    layout()
    D = np.load(OLD, allow_pickle=True)["dates"]
    con = duckdb.connect()
    con.sql("set threads=2; set memory_limit='3GB'; set enable_progress_bar=false")
    sy, M, liq = read(con, D)
    days = con.sql(f"select count(*) from '{HF / 'stock_prices.parquet'}' where symbol='SPY' and report_date >= '{FIRST_DAY}' and close > 0 and open > 0").fetchall()[0][0]
    assert days == len(D) == np.isfinite(M["C"][:, sy == "SPY"]).sum(), "the sessions of SPY differ from batch 6"
    every = {r[0] for r in con.sql(f"select distinct symbol from '{HF / 'stock_prices.parquet'}'").fetchall()}
    con.close()
    say("read", len(sy), "symbols,", len(D), "sessions")

    # Membership by rank, then the exclusions. Ranks are never filled up from below: a stock that is out leaves a gap.
    years, col = D.astype("datetime64[Y]").astype(int) + 1970, {s: i for i, s in enumerate(sy)}
    liq = liq[liq.y <= years[-1]]
    member, top = np.zeros(M["C"].shape, bool), np.zeros(M["C"].shape, bool)
    for s, y, r in zip(liq.symbol, liq.y, liq.r):
        (top if r <= LO else member)[years == y, col[s]] = True
    counts = pd.DataFrame({"rank 1001-3000 and $1m": [member[years == y].any(0).sum() for y in np.unique(years)]}, index=np.unique(years))

    def leave(s, rows, rule, note, factor=np.nan):
        k = member[rows, col[s]].sum()
        if k:
            log(rule, s, D[rows][0], rows.sum(), k, factor, note=note)
            member[rows, col[s]] = False

    prof = pd.read_parquet(HF / "stock_profile.parquet", columns=["symbol", "industry", "long_business_summary"]).drop_duplicates("symbol").set_index("symbol")
    for s, why in not_common(sy, every, prof).items():
        leave(s, years > 0, "not a common share", why)
    for s, y, kept in second_lines(liq, prof):
        leave(s, years == y, "second line of a company", f"{kept} is the other line")
    say("members by spelling, description and second lines done")

    sp = read_splits(sy)
    no_trade(M, sy, member, D)
    blank_by_hand(M, sy, member, D)
    never = splits(M, sp, sy, member, D)
    dv = pd.read_parquet(HF / "stock_dividend_events.parquet", columns=["symbol", "report_date", "amount"])
    cash = dv.assign(amount=dv.amount.astype(float)).groupby(["symbol", "report_date"]).amount.sum().to_dict()
    never += small_splits(M, sp, sy, member, D, cash)
    for r in sp.loc[never].itertuples():
        log("listed split that never happened", r.symbol, r.report_date, factor=r.f, note="its adjustment was undone above; dropped from splits_clean.parquet too")
    sp = sp.drop(never)
    half_adjusted(M, sp, sy, member, D)
    sp = sp.drop(never_happened(M, sp, sy, D)).reset_index(drop=True)
    spikes(M, sy, member, D)
    odd_opens(M, sy, member, D)
    say("price repairs done")
    for s, y, mid in pinned(M, sp, sy, D, years, liq):
        leave(s, years == y, "pinned at $10 the year before", f"median close {mid:.2f} as traded", mid)
    one_each(M["C"], twins(M["C"], member | top, D), member, top, sy, D)
    say("twins done")

    # Keep the stocks that are ever a member, and SPY.
    keep = member.any(0) | (sy == "SPY")
    sy, member = sy[keep], member[:, keep]
    M = {k: v[:, keep] for k, v in M.items()}
    global LOG
    have = set(sy)
    LOG = [x for x in LOG if x[1] in have or x[0] in ("not a common share", "second line of a company", "pinned at $10 the year before", "same share under two tickers")]
    say("symbols kept", len(sy))

    # Dividends: read_raw() and repair() of build_prices.py, on the clean split list.
    sys.path.insert(0, str(REPO / "features"))
    import build_prices as bp
    bp = tolerant(bp, sy)
    dv = pd.read_parquet(HF / "stock_dividend_events.parquet")
    dv = dv.assign(d=pd.to_datetime(dv.report_date), amount=dv.amount.astype(float))
    dv = bp.clean_dividends(dv[(dv.amount > 0) & dv.symbol.isin(sy) & (dv.d >= FIRST_DAY)], sp[["symbol", "report_date", "split_factor"]])
    dv = dv[dv.d <= D[-1]]
    if any(x[0] == "split the price missed" and x[1] == "NFE" for x in LOG):
        dv.loc[dv.symbol == "NFE", "paid"] = dv.amount       # build_prices.py divides these by 50 because its prices lacked the split; here they have it
    for s, g in dv[dv.paid != dv.amount].groupby("symbol"):
        log("dividend put on the right share count", s, g.d.iloc[0].date(), len(g), note=f"{g.amount.iloc[0]:.4g} -> {g.paid.iloc[0]:.4g}")
    P = {"dates": D, "symbols": sy, "member": member, **M}
    P["TRC"] = total_return(M, sy, D, dv)
    P["TRO"] = P["TRC"] * (M["O"].astype(np.float64) / M["C"])
    raw = P["TRC"].copy()
    P = bp.repair(P, dv)
    del P["PX"], P["R"], P["seg"]
    late_payouts(P, dv, sy, member, D)
    with np.errstate(invalid="ignore"):
        was, now = raw / before(raw)[0], P["TRC"] / before(P["TRC"])[0]
        ch = np.abs(now - was) > .005
    for t, n in np.argwhere(ch):
        log("dividend in the return corrected", sy[n], D[t], 1, member[t, n], np.nan, was[t, n], now[t, n])
    for s in {*bp.NOT_A_STOCK, *bp.BAD_FROM, *bp.BAD_DAY, *bp.RESTART} & have:
        log("by hand in batch 6, applies here too", s, bp.BAD_FROM.get(s) or bp.BAD_DAY.get(s) or bp.RESTART.get(s))
    # The four returns set by hand in panel2.py, where the stock is here.
    hand = {}
    for s, d, r in (("CHRD", "2020-11-20", -.95), ("WOLF", "2025-09-29", -.95), ("BAK", "2005-05-16", 0.), ("JCI", "2007-07-02", 0.)):
        if s in have:
            i, t = int(np.where(sy == s)[0][0]), int(np.searchsorted(D, np.datetime64(d, "D")))
            x = P["TRC"][t, i] / before(P["TRC"][:, [i]])[0][t, 0]
            hand[t, i] = r
            log("return set by hand in panel2.py", s, d, 1, member[t, i], np.nan, x, 1 + r)
            for k in ("TRC", "TRO"):
                P[k][t:, i] *= (1 + r) / x
    paid = []
    for (s, d), why in PAID.items():
        if s in have:
            i, t = int(np.where(sy == s)[0][0]), int(np.searchsorted(D, np.datetime64(d, "D")))
            x = P["TRC"][t, i] / before(P["TRC"][:, [i]])[0][t, 0]
            hand[t, i] = 0.
            log("payout missing in the source, return set to zero", s, d, 1, member[t, i], np.nan, x, 1., why)
            paid += [(s, d, x, 0)] if x < .8 else []         # a large one also splits the series, like a break
            for k in ("TRC", "TRO"):
                P[k][t:, i] *= 1 / x
    say("dividends done")
    B = [b for b in breaks(P, sy, member, D) if (b[0], b[1]) not in hand]
    pd.DataFrame([(sy[n], D[t], x, h) for t, n, x, h in B] + paid, columns=["symbol", "date", "printed_move", "hole"]).to_csv(HERE / "breaks.csv", index=False)
    say("breaks", len(B))
    for k in "HL":                                          # build_prices.repair leaves these two alone
        P[k] = np.where(np.isfinite(P["C"]), P[k], np.nan)
    P["member"] = member & np.isfinite(P["TRC"])

    f4 = {k: P[k].astype(np.float32) for k in "OCHLV"}
    for out in (S / "bt/panel.npz", S / "b6/panel/panel.npz"):
        np.savez_compressed(out, dates=D, symbols=sy, member=P["member"], TRC=P["TRC"], TRO=P["TRO"], **f4)
        say("wrote", out, f"{out.stat().st_size / 1e6:.0f} MB")

    ch = pd.DataFrame(LOG, columns=["rule", "symbol", "date", "days", "member_days", "factor", "before", "after", "note"])
    ch.sort_values(["rule", "symbol", "date"]).to_csv(HERE / "changes.csv", index=False, float_format="%.6g")
    print(ch.groupby("rule").agg(rows=("symbol", "size"), symbols=("symbol", "nunique"), days=("days", "sum"), member_days=("member_days", "sum")).to_string())
    counts["members"] = [P["member"][years == y].any(0).sum() for y in counts.index]
    counts["median per day"] = [int(np.median(P["member"][years == y].sum(1))) for y in counts.index]
    counts.index.name = "year"
    counts.to_csv(HERE / "members.csv")
    print(counts.to_string())
    print("symbols", len(sy), "ever a member", int(P["member"].any(0).sum()))

    # The clean split list, in the format of the source, and a folder that looks like hfdata but has it.
    sp[["symbol", "report_date", "split_factor"]].to_parquet(HERE / "splits_clean.parquet", index=False)
    (HERE / "hfclean").mkdir(exist_ok=True)
    for p in HF.iterdir():
        q = HERE / "hfclean" / p.name
        if not q.is_symlink() and not q.exists():
            q.symlink_to(HERE / "splits_clean.parquet" if p.name == "stock_split_events.parquet" else p.resolve())
    say("done, peak memory", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MB")


if __name__ == "__main__":
    main()
