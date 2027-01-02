"""Batch 7: prices.parquet, expected_report.parquet and market_days.parquet on the panel of the stocks ranked 1,001 to 3,000.

  OMP_NUM_THREADS=2 SIGNAL_WORK=<root> python3 -I -B run7.py

Every definition comes from build_prices.py (the copy beside this file is the repository's, unchanged). Only the way in differs:
  - the panel is already repaired, so a second repair() must not touch its returns: panel7.for_build_prices() hands over the finished
    returns and turns its breaks into segment borders, as RESTART is in build_prices.py;
  - the hand-made lists of build_prices.py are cut to the symbols that are here (done by panel7.tolerant);
  - splits are read from the clean list of the panel (hfclean).
Needs features/earnings_times.parquet (build_eightk.py) and bt/events.parquet (bt_events.py)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
S = Path(os.environ["SIGNAL_WORK"]); HERE = S / "b6/work/prices"
sys.path[:0] = [str(HERE), str(S / "b6/work/panel")]
import build_prices as bp, panel7
bp.HF = S / "b6/work/panel/hfclean"


def load(cut=None):
    """(P, dv) for the builders; cut keeps only sessions 0..cut. Same steps as panel7.for_build_prices, which has no cut."""
    if cut is None:
        return panel7.for_build_prices(bp)
    sy = np.load(S / "bt/panel.npz", allow_pickle=True)["symbols"]
    P, dv = panel7.tolerant(bp, sy).read_raw(cut)
    for k in ("BAD_FROM", "BAD_DAY", "RESTART"):
        assert all(np.datetime64(d) for d in getattr(bp, k).values())
    keep = {k: P[k].astype(float) for k in ("TRC", "TRO")}
    P = bp.repair(P, dv); P.update(keep); col = {s: i for i, s in enumerate(sy)}
    for s, d in pd.read_csv(panel7.HERE / "breaks.csv")[["symbol", "date"]].itertuples(index=False):
        if np.datetime64(d, "D") <= P["dates"][-1]:
            P["seg"][np.searchsorted(P["dates"], np.datetime64(d, "D")):, col[s]] += 1
    R = np.full(P["TRC"].shape, np.nan)
    with np.errstate(invalid="ignore"):
        R[1:] = P["TRC"][1:] / P["TRC"][:-1] - 1
    R[1:][P["seg"][1:] != P["seg"][:-1]] = np.nan
    P["R"] = R
    return P, dv


def main():
    P, dv = load()
    print("lists that apply here:", bp.NOT_A_STOCK, bp.BAD_FROM, bp.BAD_DAY, bp.RESTART, "| columns with a segment border", int((P["seg"].max(0) > 0).sum()), flush=True)
    for name, df in [("market_days", bp.build_market(P, bp.fed_days())), ("expected_report", bp.build_expected(P, bp.read_events(P["dates"]))), ("prices", bp.build_prices(P, dv))]:
        df.to_parquet(bp.OUT / f"{name}.parquet", index=False)
        print(name, df.shape, flush=True)


if __name__ == "__main__":
    main()
