"""Second version of the panel and the event table, after tonight's checks found faults in the first.

  panel.npz    the same company was in it twice under an old and a new ticker (up to 17 pairs a day), a few
               series were broken, and dividends of 50% or more were ignored (KDP 2018 showed -82%)
  events       before 2023 the date was the LAST 8-K before the 10-Q. 24% of those dates were wrong, mostly a week
               late. Now it is the 8-K with the results (item 2.02), timed to the second

Run: SIGNAL_DATA_DIR=... SIGNAL_OUT_DIR=<first version> python panel2.py <b6 folder> <new folder>
"""
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import core as k


def twins(P):
    """Columns to drop: on most days the same close as another column, so it is one share under two tickers."""
    C, M, drop = P["C"], P["member"], {}
    last = pd.DataFrame(C).apply(pd.Series.last_valid_index).fillna(-1).to_numpy()
    for s in range(300, len(C), 125):                       # look twice a year
        j = np.where(M[s] & np.isfinite(C[s]))[0]
        order = j[np.argsort(C[s, j])]
        for a, b in zip(order, order[1:]):
            if C[s, a] == C[s, b]:
                w = slice(s - 120, s + 1)
                if np.nanmean(C[w, a] == C[w, b]) > 0.9:
                    out = min(a, b, key=lambda i: (last[i], -i))        # keep the ticker that trades longest
                    drop[int(out)] = int(a + b - out)
    return drop


def main(b6, new):
    os.environ.setdefault("SIGNAL_WORK", str(Path(b6).parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "features"))
    import build_prices as bp                               # its repairs were checked by hand
    P, dv = bp.read_raw()
    raw = {c: P[c].copy() for c in ("TRC", "TRO")}
    P = bp.repair(P, dv)
    day, sy = P["dates"], P["symbols"]
    col = {s: i for i, s in enumerate(sy)}
    for s, d, r in (("CHRD", "2020-11-20", -.95), ("WOLF", "2025-09-29", -.95), ("BAK", "2005-05-16", 0.), ("JCI", "2007-07-02", 0.)):
        i, t = col[s], int(np.searchsorted(day, np.datetime64(d, "D")))         # the old shares were nearly wiped out, or a missing split
        f = P["TRC"][t - 1, i] * (1 + r) / P["TRC"][t, i]
        P["TRC"][t:, i] *= f
        P["TRO"][t:, i] *= f
    member = P["member"] & np.isfinite(P["TRC"])
    drop = twins({"C": P["C"], "member": member})
    member[:, list(drop)] = False
    print("twins dropped", len(drop), ", ".join(f"{sy[a]}={sy[b]}" for a, b in sorted(drop.items())))
    R = lambda X: X[1:] / X[:-1] - 1
    changed = np.abs(R(P["TRC"]) - R(raw["TRC"])) > .005
    print("daily returns changed by more than 0.5 points:", int((changed & P["member"][1:]).sum()))
    left = np.abs(np.where(member[1:], R(P["TRC"]), 0)) > .6
    print("member days that still move more than 60%:", int(left.sum()))
    np.savez(Path(new) / "panel.npz", dates=day, symbols=sy, member=member, TRC=P["TRC"], TRO=P["TRO"],
             **{c: P[c].astype(np.float32) for c in ("O", "C", "H", "L", "V")})

    e = pd.read_parquet(Path(b6) / "features/earnings_times.parquet")
    e = e[e.time_exact]
    e["d"] = pd.to_datetime(e.accepted_et.dt.date)
    eps = duckdb.sql(f"""select symbol, cast(report_date as date) qe, any_value(eps)::double eps
        from '{k.DATA / 'stock_tailing_eps.parquet'}' where eps is not null group by all""").df()
    eps["qe"] = pd.to_datetime(eps.qe).astype("datetime64[ns]")
    e["period_end"] = e.period_end.astype("datetime64[ns]")
    e = pd.merge_asof(e.sort_values("period_end"), eps.sort_values("qe"), left_on="period_end", right_on="qe", by="symbol",
                      direction="nearest", tolerance=pd.Timedelta(days=20)).dropna(subset=["qe"])
    prof = pd.read_parquet(k.DATA / "stock_profile.parquet", columns=["symbol", "sector", "industry"]).drop_duplicates("symbol")
    e = e.merge(prof, on="symbol", how="left").sort_values("accepted_et").drop_duplicates(["symbol", "qe"])
    e["t"] = np.searchsorted(day, e.d.to_numpy("datetime64[D]"))               # the day it came out, as in the first version
    e["bot72"], e["date_source"] = e.symbol.isin(__import__("panel").BOT72), "8-K 2.02"
    e = e[e.t < len(day)]
    e["member"] = member[e.t, e.n]
    e = e[["symbol", "qe", "eps", "d", "date_source", "accepted_et", "timing", "sector", "industry", "t", "s0", "n", "member", "bot72"]]
    e.sort_values(["t", "symbol"]).reset_index(drop=True).to_parquet(Path(new) / "events.parquet")
    print("events", len(e), "of member stocks", int(e.member.sum()), e[e.member].groupby(e.d.dt.year).size().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
