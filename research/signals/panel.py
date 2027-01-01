"""Shared point-in-time panel for the pre-registered signal tests (see ../PROTOCOL.md).

Builds, from the Hugging Face dataset files in $SIGNAL_DATA_DIR:
  panel.npz       dates, symbols and T x N float32 matrices: O, C (split-adjusted),
                  H, L, V, TRO, TRC (total-return index at open / close), plus
                  member (T x N bool: top 1,000 by PRIOR calendar-year dollar volume)
  events.parquet  one row per earnings announcement of a member stock

Needs: duckdb, numpy, pandas, pyarrow.   Run: SIGNAL_DATA_DIR=... python panel.py
"""
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
OUT = Path(os.environ.get("SIGNAL_OUT_DIR", DATA))
BOT72 = ("AAPL MSFT NVDA AMZN META GOOGL GOOG TSLA AVGO AMD NFLX CRM ORCL ADBE INTC QCOM MU TXN CSCO IBM "
         "JPM BAC WFC GS MS V MA AXP C UNH JNJ LLY PFE MRK ABBV TMO WMT COST HD LOW TGT NKE MCD SBUX DIS "
         "XOM CVX COP BA CAT GE HON UPS PG KO PEP T VZ CMCSA PYPL UBER SHOP PLTR SMCI MRVL PANW SNOW COIN "
         "ABNB F GM").split()
FIRST_DAY, TOP_N = "2004-01-01", 1000


def build_prices(con):
    p = DATA / "stock_prices.parquet"
    con.sql(f"""create or replace temp table px as
        select symbol, cast(report_date as date) d, open::double o, close::double c,
               high::double h, low::double l, volume::double v
        from '{p}' where report_date >= '{FIRST_DAY}' and close > 0 and open > 0""")
    # Rank by the PRIOR year's dollar volume, so membership is known on 1 January.
    con.sql(f"""create or replace temp table liq as
        with m as (select symbol, year(d) y, median(c*v) dv, count(*) n from px group by all)
        select symbol, y + 1 y, row_number() over (partition by y order by dv desc) r
        from m where n >= 200 and symbol not in (select symbol from etf)""")
    keep = [r[0] for r in con.sql(f"select distinct symbol from liq where r <= {TOP_N}").fetchall()]
    keep = sorted(set(keep) | set(BOT72) | {"SPY"})
    dates = [r[0] for r in con.sql("select distinct d from px where symbol='SPY' order by d").fetchall()]
    di, si = {d: i for i, d in enumerate(dates)}, {s: i for i, s in enumerate(keep)}
    con.register("keep", pd.DataFrame({"symbol": keep}))
    df = con.sql("select px.* from px join keep using(symbol)").df()
    ti = pd.to_datetime(df.d).dt.date.map(di)
    ok = ti.notna()
    df, ti = df[ok], ti[ok].astype(int).to_numpy()
    ni = df.symbol.map(si).to_numpy()
    M = {}
    for col in "ochlv":
        a = np.full((len(dates), len(keep)), np.nan, np.float32)
        a[ti, ni] = df[col].to_numpy(np.float32)
        M[col.upper()] = a
    # Dividends (already split-adjusted in the source) -> total-return index.
    div = np.zeros_like(M["C"])
    for s, d, amt in con.sql(f"""select symbol, cast(report_date as date), amount::double
            from '{DATA / 'stock_dividend_events.parquet'}'
            where symbol in (select symbol from keep) and report_date >= '{FIRST_DAY}'""").fetchall():
        if d in di and amt and amt > 0:
            div[di[d], si[s]] += amt
    C = M["C"].astype(np.float64)
    prev = pd.DataFrame(C).ffill().shift(1).to_numpy()
    yld = np.where((prev > 0) & (div / prev < 0.5), div / prev, 0.0)      # ignore absurd yields
    gross = np.nan_to_num((C / prev) * 1.0, nan=1.0) + yld
    gross = np.where(np.isfinite(gross) & (gross > 0), gross, 1.0)
    trc = np.cumprod(gross, axis=0)
    trc[np.isnan(C)] = np.nan
    M["TRC"] = trc
    M["TRO"] = trc * (M["O"] / M["C"])      # same day's open on the same index scale
    member = np.zeros(C.shape, bool)
    years = np.array([d.year for d in dates])
    for s, y in con.sql(f"select symbol, y from liq where r <= {TOP_N}").fetchall():
        if s in si:
            member[years == y, si[s]] = True
    return np.array(dates, "datetime64[D]"), np.array(keep), M, member


def build_events(con, dates, syms, member):
    # SEC stamps are UTC except 2026-06..2026-09, which arrive already in Eastern time.
    con.sql(f"""create or replace temp table fil as select distinct symbol, form_type ft,
        try_cast(nullif(filing_date,'') as date) f,
        case when filing_date between '2026-06-01' and '2026-09-30'
             then try_cast(substr(acceptance_date_time,1,19) as timestamp)
             else (try_cast(substr(acceptance_date_time,1,19) as timestamp) at time zone 'UTC')
                  at time zone 'America/New_York' end et
        from '{DATA / 'stock_sec_filing.parquet'}'
        where form_type in ('8-K','10-Q','10-K') and filing_date >= '2005-01-01'""")
    con.sql(f"""create or replace temp table eps as select symbol, cast(report_date as date) qe,
        any_value(eps)::double eps from '{DATA / 'stock_tailing_eps.parquet'}'
        where eps is not null and symbol in (select symbol from keep) group by all""")
    con.sql("""create or replace temp table pf as select e.symbol, e.qe, min(f.f) pf from eps e
        join fil f on f.symbol=e.symbol and f.ft in ('10-Q','10-K') and f.f between e.qe+8 and e.qe+100
        where e.qe >= '2005-06-30' group by all""")
    con.sql("""create or replace temp table k8 as select e.symbol, e.qe, max(k.f) d from eps e
        left join pf using(symbol,qe) join fil k on k.symbol=e.symbol and k.ft='8-K'
        and k.f between e.qe+8 and coalesce(pf.pf, e.qe+60) where e.qe >= '2005-06-30' group by all""")
    con.sql(f"""create or replace temp table cal as select symbol,
        try_cast(nullif(fiscal_quarter_ending,'') as date) fq, max(cast(report_date as date)) d,
        max(time) tm from '{DATA / 'stock_earning_calendar.parquet'}' group by all""")
    ev = con.sql("""select e.symbol, e.qe, e.eps, coalesce(c.d, k8.d) d,
          case when c.d is not null then 'calendar' else '8-K' end date_source, c.tm
        from eps e left join k8 using(symbol,qe)
        left join cal c on c.symbol=e.symbol and c.fq between e.qe-15 and e.qe+15
        where coalesce(c.d, case when e.qe < '2022-11-15' then k8.d end) is not null
        order by symbol, qe""").df()
    et = con.sql("select symbol, f d, min(et) et from fil where ft='8-K' group by all").df()
    ev = ev.merge(et, on=["symbol", "d"], how="left")
    prof = con.sql(f"""select symbol, any_value(sector) sector, any_value(industry) industry
        from '{DATA / 'stock_profile.parquet'}' group by all""").df()
    ev = ev.merge(prof, on="symbol", how="left")
    ev["d"], ev["qe"] = pd.to_datetime(ev.d), pd.to_datetime(ev.qe)
    ev = ev.sort_values("date_source").drop_duplicates(["symbol", "d"], keep="last")
    hm = ev.et.dt.hour + ev.et.dt.minute / 60
    ev["timing"] = np.select([hm >= 16, hm < 9.5, hm.notna()], ["amc", "bmo", "intraday"], "unknown")
    ev["t"] = np.searchsorted(dates, ev.d.to_numpy("datetime64[D]"))        # rolls to next session
    ev["n"] = ev.symbol.map({s: i for i, s in enumerate(syms)})
    ev = ev[ev.t < len(dates)]
    ev["member"] = member[ev.t, ev.n]
    ev["bot72"] = ev.symbol.isin(BOT72)
    return ev.sort_values(["t", "symbol"]).reset_index(drop=True)


def main():
    con = duckdb.connect()
    con.sql("set enable_progress_bar=false")
    con.sql("set threads=3")
    # A fund has no EPS history; this drops ETFs and most closed-end funds from the universe.
    con.sql(f"""create temp table etf as select distinct symbol from '{DATA / 'stock_prices.parquet'}'
        where symbol not in (select distinct symbol from '{DATA / 'stock_tailing_eps.parquet'}')""")
    dates, syms, M, member = build_prices(con)
    ev = build_events(con, dates, syms, member)
    np.savez(OUT / "panel.npz", dates=dates, symbols=syms, member=member,
             **{k: v.astype(np.float32) if k not in ("TRC", "TRO") else v for k, v in M.items()})
    ev.to_parquet(OUT / "events.parquet")
    print(f"panel {M['C'].shape}, members/day median {int(np.median(member[300:].sum(1)))}")
    m = ev[ev.member]
    print(f"events {len(ev):,}; in-universe {len(m):,}; bot72 {int(ev.bot72.sum()):,}")
    print(m.groupby(m.d.dt.year).agg(n=("symbol", "size"), stocks=("symbol", "nunique"),
          amc=("timing", lambda x: (x == "amc").mean().round(2)),
          bmo=("timing", lambda x: (x == "bmo").mean().round(2))).to_string())


if __name__ == "__main__":
    sys.exit(main())
