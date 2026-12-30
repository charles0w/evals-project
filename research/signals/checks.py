"""Pipeline checks from PROTOCOL.md: shuffled labels, random dates, planted signal."""
import numpy as np
import core as k


def base(P, ev):
    e = ev[ev.member & (ev.d >= "2007-06-01") & (ev.d <= "2022-12-31")].copy()
    e["beta"] = k.event_beta(P, e.t.to_numpy(), e.n.to_numpy())
    e["y"] = k.fwd(P, e.t.to_numpy(), e.n.to_numpy(), 20, beta=e.beta.to_numpy())
    e["q"] = e.d.dt.to_period("Q")
    return e[e.d >= "2008-01-01"].dropna(subset=["y"])


if __name__ == "__main__":
    P, ev = k.load()
    e, rng = base(P, ev), np.random.default_rng(0)
    e["x"] = rng.uniform(-0.5, 0.5, len(e))                      # a signal that means nothing
    ts, sub = [], e[["q", "y", "x"]].copy()
    for _ in range(200):
        sub["x"] = rng.permutation(sub["x"].to_numpy())
        ts.append(k.nw_t(k.fama_macbeth(sub, "y", ["x"], "q").x)[1])
    ts = np.array(ts)
    print(f"events {len(e):,}, quarters {e.q.nunique()}, sd(y20) {e.y.std():.3f}")
    print(f"1 shuffled labels: t mean {ts.mean():+.2f}, sd {ts.std():.2f}, share |t|>2.8 {np.mean(abs(ts) > 2.8):.3f}")
    e["y2"] = e.y + 0.005 * e.x
    m, t, _ = k.nw_t(k.fama_macbeth(e, "y2", ["x"], "q").x)
    m0, _, _ = k.nw_t(k.fama_macbeth(e, "y", ["x"], "q").x)
    print(f"3 planted +0.50%: recovered {100 * (m - m0):+.2f}% (t of total {t:.2f})")
    r = k.fama_macbeth(e, "y", ["x"], "q").x
    print(f"  smallest effect detectable at t=2.8: {280 * r.std() / np.sqrt(len(r)):.2f}% per 20 days, top to bottom")
