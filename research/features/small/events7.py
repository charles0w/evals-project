"""Batch 7: b6/panel/events.parquet, made by the second half of main() in signals/panel2.py, line for line, on the new panel.

  OMP_NUM_THREADS=2 SIGNAL_WORK=<root> python3 -I -B events7.py

One addition: the EPS history is filed by ticker. Where the releases belong to the company that had the ticker before, the EPS is another company's
(checked against the companies' own XBRL reports, eightk/eps_check.py). Those events are left out and counted."""
import os, sys
from pathlib import Path
S = Path(os.environ["SIGNAL_WORK"]); DATA = S / "b6/work/panel/hfclean"; os.environ["SIGNAL_DATA_DIR"] = str(DATA)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "signals"))
import duckdb, numpy as np, pandas as pd
OTHER_EPS = {"B": "2025-01-27", "HR": "2022-07-20", "ARIS": "2025-10-16"}   # Barrick's, Healthcare Trust of America's and Aris Mining's EPS before these days


def main(b6, new):
    z = np.load(Path(new) / "panel.npz", allow_pickle=True); day, member = z["dates"], z["member"]
    duckdb.sql("set threads=2"); duckdb.sql("set memory_limit='3GB'")
    e = pd.read_parquet(Path(b6) / "features/earnings_times.parquet")
    n0 = len(e); e = e[e.time_exact]; print("releases", n0, "with an exact time", len(e))
    e["d"] = pd.to_datetime(e.accepted_et.dt.date)
    eps = duckdb.sql(f"""select symbol, cast(report_date as date) qe, any_value(eps)::double eps
        from '{DATA / 'stock_tailing_eps.parquet'}' where eps is not null group by all""").df()
    eps["qe"] = pd.to_datetime(eps.qe).astype("datetime64[ns]")
    e["period_end"] = e.period_end.astype("datetime64[ns]")
    e = pd.merge_asof(e.sort_values("period_end"), eps.sort_values("qe"), left_on="period_end", right_on="qe", by="symbol",
                      direction="nearest", tolerance=pd.Timedelta(days=20)).dropna(subset=["qe"])
    print("with an EPS of the quarter", len(e))
    bad = e.d < pd.to_datetime(e.symbol.map(OTHER_EPS)); print("left out, EPS of another company:", e[bad].symbol.value_counts().to_dict()); e = e[~bad]
    prof = pd.read_parquet(DATA / "stock_profile.parquet", columns=["symbol", "sector", "industry"]).drop_duplicates("symbol")
    e = e.merge(prof, on="symbol", how="left").sort_values("accepted_et").drop_duplicates(["symbol", "qe"])
    e["t"] = np.searchsorted(day, e.d.to_numpy("datetime64[D]"))               # the day it came out, as in the first version
    e["bot72"], e["date_source"] = e.symbol.isin(__import__("panel").BOT72), "8-K 2.02"
    e = e[e.t < len(day)]
    e["member"] = member[e.t, e.n]
    e = e[["symbol", "qe", "eps", "d", "date_source", "accepted_et", "timing", "sector", "industry", "t", "s0", "n", "member", "bot72"]]
    e.sort_values(["t", "symbol"]).reset_index(drop=True).to_parquet(Path(new) / "events.parquet")
    print("events", len(e), "of member stocks", int(e.member.sum()), e[e.member].groupby(e.d.dt.year).size().to_dict(), "bot72", int(e.bot72.sum()))


if __name__ == "__main__":
    main(S / "b6", S / "b6/panel")
