"""s7/bt/events.parquet: the FIRST version of the event table (dates only), exactly as signals/panel.py builds it, on the batch 7 panel.
build_prices.py uses it to fill gaps in expected_report (foreign companies, the year before a stock joined). Run: python3 -I -B bt_events.py"""
import os, sys
S = os.environ["SIGNAL_WORK"]; os.environ["SIGNAL_DATA_DIR"] = S + "/b6/work/panel/hfclean"; os.environ["SIGNAL_OUT_DIR"] = S + "/b6/work/prices"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "signals"))
import duckdb, numpy as np, pandas as pd, panel as p
z = np.load(S + "/bt/panel.npz", allow_pickle=True); dates, syms, member = z["dates"].astype("datetime64[D]"), z["symbols"], z["member"]
con = duckdb.connect(); con.sql("set enable_progress_bar=false"); con.sql("set threads=2"); con.sql("set memory_limit='3GB'")
con.register("keep", pd.DataFrame({"symbol": [str(s) for s in syms if s != "SONN"]}))        # the source files Southern Company's reports under SONN
ev = p.build_events(con, dates, syms, member); ev.to_parquet(S + "/bt/events.parquet")
m = ev[ev.member]; print("events", len(ev), "of members", len(m), m.groupby(m.d.dt.year).size().to_dict()); print(m.date_source.value_counts().to_dict())
