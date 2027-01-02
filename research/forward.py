"""The forward test of the batch 6 leads: the same code, on months that did not exist when it was written.

The definitions are fixed by the commit that added this file (January 1, 2027). Every input is a filing, a call or a price
with the time it became public, so a month can be scored long after it has passed without cheating. Build the panel
(signals/panel.py, signals/panel2.py) and the tables (features/) from fresh downloads, then run this.

Run: SIGNAL_OUT_DIR=<panel> SIGNAL_DATA_DIR=<raw tables> SIGNAL_FEATURES=<signal tables> python forward.py [first month]
"""
import sys
import warnings

import numpy as np

import batch6_levels as L

B = L.B
LEADS = {"B3": "four account figures together", "B5": "positive, specific earnings calls", "B8": "momentum divided by risk"}
SAID = {"B3": (0.51, 0.54 / 2.60 * 142 ** .5), "B5": (0.22, 0.27 / 2.56 * 182 ** .5), "B8": (0.67, 0.73 / 2.23 * 204 ** .5)}   # % a month after costs to 2022, and its spread


def main(first="2027-01"):
    warnings.filterwarnings("ignore")
    P = B.prepare()
    P["jitter"] = np.random.default_rng(0).random(len(P["symbols"]))
    M = B.last_sessions(P)
    X = L.signals(P, M)
    whole = B.monthly(P, P["all"])
    print(f"months from {first} to {P['month'][-1]} (the last one may not be finished)")
    for name, text in LEADS.items():
        r, c = B.level_book(P, X[name], M)
        r = r - c.reindex(r.index).fillna(0.0)
        old = r.index < np.datetime64(first)
        beta = np.cov(r[old], whole.reindex(r.index)[old])[0, 1] / whole.reindex(r.index)[old].var()        # the market part, from the years before
        new = 100 * (r - beta * whole.reindex(r.index))[~old]
        mean, spread = SAID[name]
        need = int(np.ceil((2 * spread / mean) ** 2))
        if not len(new):
            print(f"{name} {text}: no month yet. Needs about {need} months before t = 2 can be expected")
            continue
        t = new.mean() / (spread / len(new) ** .5)                                                          # the spread is the old one: a few months cannot tell
        print(f"{name} {text}: {new.mean():+.2f}% a month over {len(new)} months, t {t:+.1f}. Before: {mean:+.2f}%. Needs about {need} months")


if __name__ == "__main__":
    main(*sys.argv[1:2])
