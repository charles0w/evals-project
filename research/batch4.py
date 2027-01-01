"""Batch 4: does the bot's option exit suit its model? Rules are fixed in PROTOCOL-batch4.md.

Two people built this separately. They differed in two small ways, and this script uses the reading
closest to the page for each: a snapshot needs the close just before it, and an event needs closes
for the entry session AND the next 40. Session 1 is the entry session, so "the 5th session" is entry + 4.

Run: SIGNAL_OUT_DIR=<panel dir> SIGNAL_DATA_DIR=<raw data dir> python batch4.py <path to ai-trading-bot> [out.json]
Set EVALS_RESEARCH=<evals repo>/research if this file is not in that folder.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.dont_write_bytecode = True
RESEARCH = Path(os.environ.get("EVALS_RESEARCH", Path(__file__).resolve().parent))
sys.path[:0] = [str(RESEARCH), str(RESEARCH / "signals")]
import core as k  # noqa: E402
from model_audit import add_model_score  # noqa: E402
RATE, SPREAD, SHARE_COST, J = 0.03, 0.045, 0.0005, 25          # J sessions always cover 25 calendar days
OPTIONS, SHAPES = ("S0", "S1", "S2", "S3", "S4"), ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
SPANS = {"PRIMARY": k.PRIMARY, "CONFIRM": k.CONFIRM}


# ---- option prices and trades ----

def bs(S, K, T, v, c, r=RATE):
    """European Black-Scholes price without dividends. c is +1 for a call, -1 for a put."""
    sd = v * np.sqrt(T)
    d1 = (np.log(S / K) + (r + v * v / 2) * T) / sd
    return c * (S * ndtr(c * d1) - K * np.exp(-r * T) * ndtr(c * (d1 - sd)))


def trade(shape, x, iv, side, s=SPREAD, fall=0.0, r=RATE, fifth=4):
    """Profit / entry stock price, profit / price paid, exit column (0 = close of the entry session).

    x: S0 entry open, path closes from the entry session on, el calendar days since entry, dte days to expiry.
    """
    S0, path, el, dte, i = *(x[a] for a in ("S0", "path", "el", "dte")), np.arange(len(x["S0"]))
    if shape in ("S5", "S6"):
        j = np.full(len(S0), fifth) if shape == "S5" else (el >= 25).argmax(1)
        g = path[i, j] / S0
        u = side * (g - 1) - SHARE_COST * (1 + g)
        return u, u, j
    K = S0 * (1 - 0.05 * side * (shape == "S4"))
    vol = np.clip(iv[:, None] * (1 - fall * np.minimum(np.arange(1, path.shape[1] + 1), 10) / 10), 0.10, 2.0)
    mid0 = bs(S0, K, dte / 365, np.clip(iv, 0.10, 2.0), side, r)
    left = np.maximum(dte[:, None] - el, 0.01)                  # only columns after the exit can reach 0
    mid = bs(path, K[:, None], left / 365, vol, side[:, None], r)
    out, gain = (el >= 25) | (dte[:, None] - el <= 5), mid / mid0[:, None] - 1
    if shape in ("S0", "S3", "S4"):
        out |= gain <= -0.30
    if shape in ("S0", "S4"):
        out |= gain >= 0.50
    assert out.any(1).all()
    j = np.full(len(S0), fifth) if shape == "S1" else out.argmax(1)
    paid = mid0 * (1 + s / 2)
    u = mid[i, j] * (1 - s / 2) - paid
    return u / S0, u / paid, j


# ---- inputs ----

def rv60(P, last, n, skip):
    """Annualised sd of the 60 daily log returns ending at close `last`, without the sessions in `skip`."""
    i = last[:, None] + np.arange(-60, 1)
    x = np.diff(np.log(P["C"][i, n[:, None]].astype(float)), axis=1)
    for s in skip:
        x[i[:, 1:] == s[:, None]] = np.nan
    return np.nanstd(x, axis=1, ddof=1) * 252 ** 0.5


def days_to_expiry(day):
    """Calendar days to the third Friday closest to 35 days out, 17 to 53 away. A tie goes to the nearer one."""
    first = pd.date_range("2004-01-01", "2028-12-01", freq="MS")
    friday = (first + pd.to_timedelta((4 - first.weekday) % 7 + 14, unit="D")).to_numpy("datetime64[D]")
    gap = (friday[None, :] - day[:, None]).astype(int)
    g = gap[np.arange(len(day)), np.where((gap >= 17) & (gap <= 53), np.abs(gap - 35), 999).argmin(1)]
    assert ((g >= 17) & (g <= 53)).all()
    return g


def iv_multiplier(P, ev, repo):
    """Median implied / realised volatility over the bot's snapshots (symbols outside the panel cannot be used)."""
    s = pd.read_json(Path(repo) / "data/chain_snapshots.jsonl", lines=True)
    col, day = {a: i for i, a in enumerate(P["symbols"])}, pd.to_datetime(s.date).to_numpy("datetime64[D]")
    has_close = np.busday_offset(day, -1, roll="forward") <= P["dates"][-1]
    use = s.symbol.isin(col).to_numpy() & has_close
    s, last = s[use], np.searchsorted(P["dates"], day[use]) - 1
    ann = {a: g.t.to_numpy() for a, g in ev.groupby("symbol")}
    width = max(len(ann.get(a, ())) for a in s.symbol)
    skip = np.array([np.pad(ann.get(a, np.array([], int)), (0, width - len(ann.get(a, ()))), constant_values=-1) for a in s.symbol]).T
    ratio = s.atm_iv.to_numpy() / rv60(P, last, s.symbol.map(col).to_numpy(), skip)
    return float(np.nanmedian(ratio)), s.assign(ratio=ratio)


def inputs(P, e, delay=0):
    """Prices from the open of session announcement + 2 + delay. ok = closes exist for entry and 40 more sessions."""
    t, n, T = e.t.to_numpy(), e.n.to_numpy(), len(P["dates"])
    ok = t + 2 + delay + 40 < T
    a = np.where(ok, t + 2 + delay, T - 41)
    full = P["C"][a[:, None] + np.arange(41), n[:, None]].astype(float)
    day = P["dates"][a[:, None] + np.arange(J)]
    x = {"S0": P["O"][a, n].astype(float), "path": full[:, :J], "el": (day - day[:, :1]).astype(int),
         "dte": days_to_expiry(day[:, 0]), "rv": rv60(P, a - 1, n, [t])}
    return x, ok & np.isfinite(full).all(1) & np.isfinite(x["S0"]) & np.isfinite(x["rv"])


# ---- statistics ----

def quarters(v, q, least=10):
    g = pd.Series(v).groupby(q).agg(["mean", "size"])
    return g["mean"][g["size"] >= least]


def row(v, q, least=10):
    b = quarters(v, q, least)
    return {"mean_pct": round(100 * b.mean(), 4), "t": round(float(k.plain_t(b)), 3), "quarters": len(b), "trades": int(np.isin(q, b.index).sum())}


def edge(v, every, q, called):
    """Question 2. v: the model's trades. every: the same shape bought on every event."""
    d = (v - pd.Series(every).groupby(q).transform("mean").to_numpy())[called]
    qq = q[called]
    keep = pd.Series(d).groupby(qq).transform("size").to_numpy() >= 10
    d, qq = d[keep], qq[keep]
    r, n, G, sd = row(d, qq), len(d), len(np.unique(qq)), d.std(ddof=1)
    deff = (pd.Series(d - d.mean()).groupby(qq).sum() ** 2).sum() * G / (G - 1) / n ** 2 / (sd ** 2 / n)
    need = (1.959964 + 0.841621) ** 2 * sd ** 2 * deff / quarters(d, qq).mean() ** 2
    return {"edge_pct": r["mean_pct"], "t": r["t"], "sd_pct": round(100 * sd, 3), "cluster_ratio": round(deff, 3), "trades_needed": round(need),
            "trades_needed_at_half_this_edge": round(4 * need), "edge_if_trades_count_equally_pct": round(100 * d.mean(), 4)}


# ---- checks ----

def check_prices():
    g = np.random.default_rng(0)
    S, K, T, v = g.uniform(5, 500, 9999), g.uniform(5, 500, 9999), g.uniform(5, 53, 9999) / 365, g.uniform(.1, 2, 9999)
    gap = bs(S, K, T, v, 1) - bs(S, K, T, v, -1) - (S - K * np.exp(-RATE * T))
    # By hand: stock 100, strike 100, 30% volatility, 35 days. Five sessions (4 days) later the stock is at 103.
    a, b = float(bs(100., 100., 35 / 365, .3, 1)), float(bs(103., 100., 31 / 365, .3, 1))
    return {"parity_largest_gap_dollars": float(np.abs(gap).max()), "hand_mid_at_entry": round(a, 4), "hand_mid_at_exit": round(b, 4),
            "hand_profit_pct_of_stock": round(b * .9775 - a * 1.0225, 4), "hand_profit_pct_of_premium": round(100 * (b * .9775 / (a * 1.0225) - 1), 2)}


def check_zero_drift(P, N=200_000, vol=0.30):
    """A stock without drift, implied = realised volatility, no interest, one clock: must lose the spread."""
    g = np.random.default_rng(1)
    day = P["dates"][g.integers(300, len(P["dates"]) - 41, N)[:, None] + np.arange(J)]
    el = (day - day[:, :1]).astype(int)
    var = np.diff(el, axis=1, prepend=0) * vol ** 2 / 365
    x = {"S0": np.full(N, 100.), "el": el, "dte": days_to_expiry(day[:, 0])}
    x["path"] = 100 * np.exp(np.cumsum(g.standard_normal(el.shape) * np.sqrt(var) - var / 2, axis=1))
    res = {}
    for nm, c in (("call", 1.), ("put", -1.)):
        for h in OPTIONS:
            u = trade(h, x, np.full(N, vol), np.full(N, c), r=0.)[0]
            cost = SPREAD * bs(100., 100. * (1 - .05 * c * (h == "S4")), x["dte"] / 365, vol, c, 0.) / 100
            res[f"{h} {nm}"] = {"profit_pct": round(100 * u.mean(), 3), "spread_pct": round(100 * cost.mean(), 3), "t_of_gap": round(float(k.plain_t(u + cost)), 2)}
    return res


def flip_days(e, x, iv, side, q, span, N=100):
    """What the price rule and the exit rule produce on their own. Every move keeps its real size, but a coin decides
    the direction of each calendar day (one coin for all stocks), so no drift, trend or model skill is left."""
    g, got, ret = np.random.default_rng(2), {}, x["path"] / np.column_stack([x["S0"], x["path"][:, :-1]]) - 1
    use = (span["PRIMARY"] | span["CONFIRM"]) & (np.abs(ret) < .95).all(1)
    y, ret, when = {a: v[use] for a, v in x.items()}, ret[use], e.t.to_numpy()[use][:, None] + 2 + np.arange(J)
    for _ in range(N):
        y["path"] = y["S0"][:, None] * np.cumprod(1 + g.choice([-1., 1.], when.max() + 1)[when] * ret, axis=1)
        u = {h: trade(h, y, iv[use], side[use])[0] for h in OPTIONS}
        for h in OPTIONS[1:]:
            for w, s in span.items():
                r = row((u[h] - u["S0"])[s[use]], q[use & s])
                got.setdefault(f"{h} {w}", []).append((r["mean_pct"], r["t"]))
    return {a: {"mean_pct": round(v[:, 0].mean(), 4), "sd_pct": round(v[:, 0].std(ddof=1), 4), "mean_t": round(v[:, 1].mean(), 2),
                "share_with_t_at_least_2.6": round((v[:, 1] >= 2.6).mean(), 3)} for a, v in ((a, np.array(v)) for a, v in got.items())}


# ---- run ----

def prepare(repo):
    P, ev = k.load()
    m = json.loads((Path(repo) / "data/model.json").read_text())
    e = add_model_score(P, k.event_frame(P, ev), m).dropna(subset=["p_up", "y5"]).reset_index(drop=True)
    return P, ev, e


def main(repo, out=None):
    P, ev, e = prepare(repo)
    m, snaps = iv_multiplier(P, ev, repo)
    x, ok = inputs(P, e)
    late, late_ok = inputs(P, e, delay=1)
    p, q, bot = e.p_up.to_numpy(), e.q.astype(str).to_numpy(), e.bot72.to_numpy()
    side, long_, called = np.where(p <= .45, -1., 1.), np.ones(len(e)), (p >= .55) | (p <= .45)
    span = {w: e.index.isin(k.between(e, s).index) for w, s in SPANS.items()}
    R = {"iv_multiplier": round(m, 4), "snapshots_used": int(np.isfinite(snaps.ratio).sum()), "checks": {**check_prices(), "zero_drift": check_zero_drift(P)}}
    R["trades"] = {w: {"events": int(g.sum()), "events_with_prices": int((g & ok).sum()), "calls": int((g & ok & (p >= .55)).sum()), "puts": int((g & ok & (p <= .45)).sum()),
                       "skipped": int((g & ok & ~called).sum()), "bot72_trades": int((g & ok & called & bot).sum())} for w, g in span.items()}

    runs = {"base": {h: trade(h, x, m * x["rv"], side) for h in SHAPES}}
    for nm, y, mult, kw in (("iv_x0.85", x, .85, {}), ("iv_x1.15", x, 1.15, {}), ("iv_falls_15pct", x, 1, {"fall": .15}), ("spread_10pct", x, 1, {"s": .10}), ("entry_one_later", late, 1, {})):
        runs[nm] = {h: trade(h, y, m * mult * y["rv"], side, **kw) for h in OPTIONS}

    def diff(case, h, g):
        g = g & late_ok if case == "entry_one_later" else g
        return row((runs[case][h][0] - runs[case]["S0"][0])[g], q[g])

    R["q1"] = {}
    for h in OPTIONS[1:]:
        r = {w: diff("base", h, g & ok & called) for w, g in span.items()}
        r |= {"bot72_" + w: diff("base", h, g & ok & called & bot) for w, g in span.items()}
        r |= {"sensitivity_" + w: {c: diff(c, h, g & ok & called) for c in runs if c != "base"} for w, g in span.items()}
        others = [r["CONFIRM"], r["bot72_PRIMARY"], *r["sensitivity_PRIMARY"].values()]
        r["same_sign_everywhere"] = all(z["mean_pct"] * r["PRIMARY"]["mean_pct"] > 0 for z in others)
        r["passes"] = bool(r["PRIMARY"]["t"] >= 2.6 and r["same_sign_everywhere"])
        R["q1"][h] = r
    passed = {h: r["PRIMARY"]["t"] for h, r in R["q1"].items() if r["passes"]}
    R["decision"] = f"change the bot to {max(passed, key=passed.get)}" if passed else "leave the bot alone"

    # Attempts to break the answer. None of these can change the decision above.
    g = span["PRIMARY"] & ok & called
    d = {h: (runs["base"][h][0] - runs["base"]["S0"][0])[g] for h in OPTIONS[1:]}
    R["attacks_PRIMARY"] = {
        "built_in_effect_with_day_directions_flipped": flip_days(e, x, m * x["rv"], side, q, {w: s & ok & called for w, s in span.items()}),
        "smallest_quarter_allowed": {str(n): {h: row(v, q[g], n) for h, v in d.items()} for n in (200, 300, 400, 500)},
        "without_2020Q2": {h: row(v[q[g] != "2020Q2"], q[g][q[g] != "2020Q2"]) for h, v in d.items()},
        "multiplier": {str(a): {h: row((trade(h, x, a * x["rv"], side)[0] - trade("S0", x, a * x["rv"], side)[0])[g], q[g]) for h in d} for a in (.6, .8, 1.1, 1.3, 1.5)},
        "S4_with_no_spread": row((trade("S4", x, m * x["rv"], side, s=0.)[0] - trade("S0", x, m * x["rv"], side, s=0.)[0])[g], q[g])}

    R["q2"], R["shape_means"] = {}, {w: {} for w in span}
    for h in SHAPES:
        every = trade(h, x, m * x["rv"], long_)[0]
        R["q2"][h] = {w: edge(runs["base"][h][0][g & ok], every[g & ok], q[g & ok], called[g & ok]) for w, g in span.items()}
        for w, g in span.items():
            g = g & ok & called
            u, on_premium, j = (v[g] for v in runs["base"][h])
            R["shape_means"][w][h] = {"mean_pct": round(100 * u.mean(), 4), "quarter_mean_pct": row(u, q[g])["mean_pct"], "t": row(u, q[g])["t"], "on_premium_pct": round(100 * on_premium.mean(), 2),
                                      "on_premium_quarter_mean_pct": round(100 * quarters(on_premium, q[g]).mean(), 2), "win_rate": round((u > 0).mean(), 3), "sessions_held": round(j.mean() + 1, 2)}
    Path(out or "/dev/stdout").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
