"""Test the bot's shipped model (data/model.json) on history it never saw.

The model was trained in mid-2026 on roughly three years of ~40 names, so 2008-2022 is
genuinely out of sample. Not one of the 24 registered tests: this is an audit of the
incumbent, and it sets the bar a replacement must clear.

Run: SIGNAL_OUT_DIR=<panel dir> python model_audit.py <path to ai-trading-bot> [out.json]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "signals"))
import core as k  # noqa: E402


def add_model_score(P, e, m):
    """Bot features at the close of session d+1, the last close known before entry at the open of d+2."""
    t, n = e.t.to_numpy() + 1, e.n.to_numpy()
    ok = (t >= 274) & (t < len(P["dates"]))
    t = np.where(ok, t, 274)
    C, W = P["C"], m["weights"]
    x = {"post_earnings_return": C[t, n] / C[e.t.to_numpy(), n] - 1,
         "mom_12_1": C[t - 21, n] / C[t - 273, n] - 1, "mom_6_1": C[t - 21, n] / C[t - 147, n] - 1,
         "realized_vol_20d": np.array([np.std(np.diff(np.log(C[a - 20:a + 1, b])), ddof=1) * 252 ** .5 for a, b in zip(t, n)]),
         "sue": np.clip(np.nan_to_num(e.sue.to_numpy()), -10, 10)}
    z = m["bias"] + sum(W[f] * v for f, v in x.items())
    e["p_up"] = np.where(ok, 1 / (1 + np.exp(-z)), np.nan)
    for f, v in x.items():
        e["f_" + f] = v
    return e


def main(repo, out=None):
    P, ev = k.load()
    m = json.load(open(Path(repo) / "data/model.json"))
    e = add_model_score(P, k.event_frame(P, ev), m).dropna(subset=["p_up", "y5"])
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["raw5"] = k.fwd(P, t, n, 5, beta=np.zeros(len(e)))
    # The 42 names in ai-trading-bot/scripts/train_model.py. If the model merely recited its
    # training rows, it would do best on these.
    src = (Path(repo) / "scripts/train_model.py").read_text()
    train = set(re.findall(r'"([A-Z]+)"', src[src.index("DEFAULT_UNIVERSE"):src.index("]", src.index("DEFAULT_UNIVERSE"))]))
    seen = e.symbol.isin(train)
    res = {"weights": m["weights"], "bias": m["bias"], "default_training_names": len(train)}
    for uni, g in (("top1000", e), ("bot72", e[e.bot72]), ("on training list", e[seen]), ("not on training list", e[~seen])):
        for nm, span in (("2008-2022", k.PRIMARY), ("2023-2026", k.CONFIRM)):
            d = k.between(g, span).copy()
            d["r"] = k.xrank(d, "p_up", "q")
            mn = 100 if uni in ("top1000", "not on training list") else 20
            row = {"events": len(d), "share_up_calls": round(float((d.p_up > .52).mean()), 3),
                   "hit_rate_on_calls": round(float(np.where(d.p_up > .52, d.raw5 > 0, d.raw5 < 0)[(d.p_up - .5).abs() >= .02].mean()), 3),
                   "always_up_rate": round(float((d.raw5 > 0)[(d.p_up - .5).abs() >= .02].mean()), 3)}
            for H in k.HORIZONS:
                b = k.fama_macbeth(d, f"y{H}", ["r"], "q", min_n=mn).r
                mu, tt, _ = k.nw_t(b)
                row[f"top_minus_bottom_{H}d_pct"], row[f"t_{H}d"] = round(100 * mu, 2), round(tt, 2)
            res[f"{uni} {nm}"] = row
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
