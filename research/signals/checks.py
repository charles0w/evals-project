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


def moved_events(P, ev, d, rng=None, shift=None, H=20, after=None):
    """Same stocks and scores, different dates.

    shift: a fixed number of sessions from the print (negative = before it).
    after: a random session up to `after` sessions AFTER the print, with no print by the stock in the
    whole window.

    PROTOCOL.md asked for "a random non-earnings date for the same stock". Drawing from anywhere
    in the sample is look-ahead half the time: it pairs a surprise with prices from before it was
    announced, and it "found" +0.4% (t 2.9). Only later dates are a fair placebo.
    """
    t0, T = d.t.to_numpy(), len(P["dates"])
    if shift is not None:
        t = t0 + shift
    else:
        prints = {n: np.sort(g.to_numpy()) for n, g in ev.groupby("n").t}
        t = np.full(len(d), -1)
        for i, (n, x) in enumerate(zip(d.n, t0)):
            c = rng.integers(x + 43, x + after, 40)          # past this print's own drift window
            c = c[c < T - H - 5]
            c = c[np.searchsorted(prints[n], c - 1) == np.searchsorted(prints[n], c + H + 2, "right")]
            t[i] = c[0] if len(c) else -1
    ok = (t > 260) & (t + 1 + H < T)
    m, t = d[ok].copy(), t[ok]
    m["y"] = k.fwd(P, t, m.n.to_numpy(), H, beta=k.event_beta(P, t, m.n.to_numpy()))
    m["q"] = pd.to_datetime(P["dates"][t]).to_period("Q")
    return m


def placebo(P, ev, d, rng, n_draws=5):
    r = np.array([slope(moved_events(P, ev, d, rng, after=250), "y", "sue_r") for _ in range(n_draws)])
    return {"mean_pct": round(r[:, 0].mean(), 2), "mean_t": round(r[:, 1].mean(), 2), "range_pct": [r[:, 0].min(), r[:, 0].max()]}


if __name__ == "__main__":
    P, ev = k.load()
    e, rng = k.event_frame(P, ev), np.random.default_rng(0)
    d = k.between(e, k.PRIMARY).dropna(subset=["y20", "sue_r"]).copy()
    ts, sh = [], d[["q", "y20", "sue_r"]].copy()
    for _ in range(200):                                       # labels shuffled within each quarter
        sh["y20"] = d.groupby("q").y20.transform(lambda v: rng.permutation(v.to_numpy()))
        ts.append(k.nw_t(k.fama_macbeth(sh, "y20", ["sue_r"], "q").sue_r)[1])
    ts = np.array(ts)
    d["planted"] = d.y20 + 0.005 * d.sue_r
    out = {"events": len(d), "quarters": int(d.q.nunique()),
           "shuffled_labels": {"t_mean": round(ts.mean(), 2), "t_sd": round(ts.std(), 2), "share_abs_t_over_2.8": round(float((abs(ts) > 2.8).mean()), 3)},
           "planted_0.50pct_recovered": round(slope(d, "planted", "sue_r")[0] - slope(d, "y20", "sue_r")[0], 2),
           # Surprise rank against the return in each window. fwd() enters at the open of t+2.
           "20_sessions_ending_2_before_print": slope(moved_events(P, ev, d, shift=-23), "y", "sue_r"),
           "announcement_reaction": slope(d, "ear", "sue_r"),
           "5_sessions_after_entry": slope(d, "y5", "sue_r"),
           "20_sessions_after_entry": slope(d, "y20", "sue_r"),
           "60_sessions_after_entry": slope(d, "y60", "sue_r"),
           "placebo_random_later_dates": placebo(P, ev, d, rng)}
    print(json.dumps(out, indent=1, default=float))
    (Path(__file__).resolve().parents[1] / "results" / "checks.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
