"""Pipeline checks promised in ../PROTOCOL.md, plus a positive control.

Run: SIGNAL_OUT_DIR=... SIGNAL_DATA_DIR=... python checks.py     (about a minute)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core as k


def slope(d, y, x="x"):
    m, t, _ = k.nw_t(k.fama_macbeth(d, y, [x], "q")[x])
    return round(100 * m, 2), round(t, 2)


def moved_events(P, ev, d, rng, lo=None, hi=None):
    """Give each event a new date for the same stock, then recompute its 20-day label.

    lo/hi: a random session that many sessions from the print. Neither: any session in
    2008-2022 at least 15 sessions from every print, which is the placebo PROTOCOL.md asks for.
    The first version drew from 60 sessions either side of the print and "found" +0.98% (t 4.7).
    That was real: stocks rise BEFORE good news. It needs tomorrow's surprise, so it is no signal.
    """
    prints = {n: np.sort(g.to_numpy()) for n, g in ev.groupby("n").t}
    a, z = np.searchsorted(P["dates"], np.array(k.PRIMARY, "datetime64[D]"))
    t = np.full(len(d), -1)
    for i, (n, t0) in enumerate(zip(d.n, d.t)):
        c = rng.integers(a, z - 25, 25) if lo is None else rng.integers(t0 + lo, t0 + hi, 25)
        c = c[(c > 260) & (c < len(P["dates"]) - 25)]
        far = np.min(np.abs(c[:, None] - prints[n][None, :]), axis=1) >= (15 if lo is None else 0)
        c = c[far & P["member"][c, n]]
        t[i] = c[0] if len(c) else -1
    m, t = d[t >= 0].copy(), t[t >= 0]
    m["y20"] = k.fwd(P, t, m.n.to_numpy(), 20, beta=k.event_beta(P, t, m.n.to_numpy()))
    m["q"] = pd.to_datetime(P["dates"][t]).to_period("Q")
    return m


def draws(P, ev, d, rng, lo=None, hi=None, k_draws=5):
    r = np.array([slope(moved_events(P, ev, d, rng, lo, hi), "y20", "sue_r") for _ in range(k_draws)])
    return {"mean_pct": round(r[:, 0].mean(), 2), "mean_t": round(r[:, 1].mean(), 2),
            "range_pct": [r[:, 0].min(), r[:, 0].max()]}


if __name__ == "__main__":
    P, ev = k.load()
    e, rng = k.event_frame(P, ev), np.random.default_rng(0)
    d = k.between(e, k.PRIMARY).dropna(subset=["y20", "sue_r"]).copy()
    d["x"] = rng.uniform(-0.5, 0.5, len(d))
    base, s, ts = slope(d, "y20")[0], d[["q", "y20", "x"]].copy(), []
    for _ in range(100):
        s["x"] = rng.permutation(s["x"].to_numpy())
        ts.append(k.nw_t(k.fama_macbeth(s, "y20", ["x"], "q").x)[1])
    ts = np.array(ts)
    d["planted"] = d.y20 + 0.005 * d.x
    out = {"events": len(d), "quarters": int(d.q.nunique()),
           "shuffled_labels": {"t_mean": round(ts.mean(), 2), "t_sd": round(ts.std(), 2), "share_abs_t_over_2.8": round(float((abs(ts) > 2.8).mean()), 3)},
           "planted_0.50pct_recovered": round(slope(d, "planted")[0] - base, 2),
           "surprise_vs_return_20d_after_entry": slope(d, "y20", "sue_r"),
           # One random draw is noisy, so each of these averages five.
           "placebo_random_dates_same_stock": draws(P, ev, d, rng),
           "placebo_25_to_55_sessions_after_print": draws(P, ev, d, rng, 25, 55),
           "not_tradeable_20d_before_print": draws(P, ev, d, rng, -60, -25),
           "positive_control_announcement_reaction": slope(d, "ear", "sue_r")}
    print(json.dumps(out, indent=1, default=float))
    (Path(__file__).resolve().parents[1] / "results" / "checks.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
