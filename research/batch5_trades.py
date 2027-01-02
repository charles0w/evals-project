"""Batch 5, step 1: the list of trades. Rules are fixed in PROTOCOL-batch5.md.

Runs on your own computer, because it needs the big price panel. The list holds no Alpaca data and no
dollar prices, only ratios, so that step 2 (research/real_options.py in the repo ai-trading-bot) can compare:
model_price is batch 4's option price / stock price at entry, model_s0 and model_s1 are batch 4's results / stock
price, and day_move is the stock's close / open - 1 on the entry session.

Run: SIGNAL_OUT_DIR=<panel dir> SIGNAL_DATA_DIR=<raw data dir> python batch5_trades.py <path to ai-trading-bot> [trades.csv]
Set EVALS_RESEARCH=<evals repo>/research if this file is not in that folder.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("EVALS_RESEARCH", str(Path(__file__).resolve().parent)))
import batch4 as b  # noqa: E402

FIRST, LAST = np.datetime64("2024-02-15"), np.datetime64("2026-11-30")      # entry sessions


def expiry(day, sessions):
    """Batch 4's monthly expiry. When that Friday is a market holiday, the options expire on Thursday."""
    friday = day + b.days_to_expiry(day)
    assert friday.max() <= sessions[-1]
    return friday - (~np.isin(friday, sessions)).astype(int)


def near_split(symbols, entry, sessions):
    """True if the stock split between 10 sessions before the entry session and 30 sessions after it."""
    s = pd.read_parquet(b.k.DATA / "stock_split_events.parquet")
    s["at"] = np.searchsorted(sessions, pd.to_datetime(s.report_date).to_numpy("datetime64[D]"))
    when = s.groupby("symbol")["at"].apply(list).to_dict()
    return np.array([any(i - 10 <= at <= i + 30 for at in when.get(a, [])) for a, i in zip(symbols, entry)])


def select(repo):
    """Batch 4's trades with entry in the batch 5 period: panel, events, batch 4's inputs, volatility, side, entry session."""
    P, ev, e = b.prepare(repo)
    x, ok = b.inputs(P, e)
    iv = b.iv_multiplier(P, ev, repo)[0] * x["rv"]
    p, entry = e.p_up.to_numpy(), np.minimum(e.t.to_numpy() + 2, len(P["dates"]) - 2)
    day = P["dates"][entry]
    use = ok & ((p >= .55) | (p <= .45)) & (day >= FIRST) & (day <= LAST)
    return P, e[use].reset_index(drop=True), {a: v[use] for a, v in x.items()}, iv[use], np.where(p <= .45, -1., 1.)[use], entry[use]


def main(repo, out="trades.csv"):
    P, e, x, iv, side, entry = select(repo)
    days, n = P["dates"], e.n.to_numpy()
    t = pd.DataFrame({
        "symbol": e.symbol, "entry_date": days[entry], "side": np.where(side > 0, "call", "put"),
        "quarter": e.q.astype(str),                                           # of the earnings report, as in batch 4
        "bot72": e.bot72.astype(int), "expiry": expiry(days[entry], days), "split": near_split(e.symbol, entry, days).astype(int),
        "late_entry_date": days[entry + 1], "late_expiry": expiry(days[entry + 1], days),      # for "entry one session later"
        "model_price": b.bs(1., 1., x["dte"] / 365, np.clip(iv, .10, 2.), side),
        "model_s0": b.trade("S0", x, iv, side)[0], "model_s1": b.trade("S1", x, iv, side)[0],
        "day_move": P["C"][entry, n] / P["O"][entry, n] - 1.})
    t.to_csv(out, index=False, float_format="%.8f", date_format="%Y-%m-%d")
    print(f"{len(t)} trades, {t.bot72.sum()} on the bot's 72 names, {t.split.sum()} near a split ({(t.split * t.bot72).sum()} of the 72)")
    print("Batch 4's lead of S1 on these trades:", b.row((t.model_s1 - t.model_s0).to_numpy(), t.quarter.to_numpy()))
    print(t.groupby("quarter").agg(trades=("symbol", "size"), bot72=("bot72", "sum"), split=("split", "sum")).T.to_string())
    print("Expiries that are not a Friday:", t.expiry[t.expiry.dt.day_of_week != 4].value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
