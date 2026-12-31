"""Earnings-drift signals E01, E02, E04 and E07 from ../test_queue.json, under ../PROTOCOL.md.

Needs: SIGNAL_OUT_DIR (panel.npz, events.parquet) and SIGNAL_DATA_DIR (raw parquet files).
Run: python research/signals/test_pead.py     Writes: research/results/pead.json
"""
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import core as k

DATA = Path(os.environ.get("SIGNAL_DATA_DIR", "."))
RESULTS = Path(__file__).resolve().parents[1] / "results" / "pead.json"
FIVE_SECTORS = ("Industrials", "Consumer Cyclical", "Energy", "Technology", "Financial Services")
SECTOR_MIN_N = 10       # smallest prior-91-day window that gives a within-sector rank
SUBSET_MIN_N = 30       # events per quarter for the small descriptive cuts (bot72, largest 100)

# Entries marked CORRECTED replaced a less literal reading after an independent rebuild disagreed on E04. Each was ruled
# on from the spec's wording alone; "first_run" in the results file keeps the original numbers. The rest predate any run.
CHOICES = {
    "all": [
        "CORRECTED: the $5 floor uses the open of d+2 as it traded, with later splits undone (PROTOCOL.md: 'price at "
        "least $5 at entry'). the first version of core.event_frame used the close of d+1 adjusted for FUTURE splits, which is look-ahead.",
        "CORRECTED: SUE uses every quarter with EPS on file (E01: 'previous 8 seasonal changes'). the first version of core.event_frame saw "
        "only quarters whose announcement date is known, which leaves 1,148 universe events from 2023 on without a SUE.",
        "CORRECTED: d is the session the announcement rolls to (E01), for the quarter, the sample split and the 91 days.",
        "CORRECTED: an announcement without a beta still counts in the prior-91-day ranking window.",
        "Quintiles come from the prior-91-day percentile rank p: quintile = floor(5p) + 1, capped at 5.",
        "Cuts restrict the regression sample only; scores stay ranked against all universe events.",
        "bot72 and largest-100 cuts need 30 events a quarter, not 100, because they can never reach 100.",
    ],
    "E01": ["The sector benchmark is stock return minus sector-ex-self return over the same window, with no beta."],
    "E02": ["CORRECTED: the announcement return uses price closes, as the formula says; core.add_ear includes dividends.",
            "The verdict still requires the CONFIRM sign (PROTOCOL.md); PRIMARY already ends in 2022, as the spec asks."],
    "E04": [
        "CORRECTED: the base is the average of ALL events in the quarter, as the spec says ('the average event as the "
        "base'). The first run used a plain intercept, which makes the middle three quintiles the base.",
        "S&P 100-like = the 100 largest announcers each quarter by market cap on the last session before the quarter, "
        "using the latest share count dated at least 90 days earlier.",
    ],
    "E07": [
        "The regression is y on SUE_sec and Score = SUE_sec x C, with no separate C dummy, as the spec lists it.",
        "Within-sector ranks need at least 10 announcements in the prior 91 days (the spec gives no minimum).",
        "Sector return = equal-weight universe members excluding the stock: open-to-close on the entry day, then "
        "compounded daily, so the sector leg is rebalanced daily.",
        "'Financials' is the dataset's 'Financial Services' label.",
    ],
}


def frame(P, ev):
    """core.event_frame with the CORRECTED readings above."""
    e = k.add_full_sue(ev[ev.member & (ev.d >= "2005-01-01")])
    e["d"] = pd.to_datetime(P["dates"][e.t])
    e = e[e.t + 2 < len(P["dates"])]
    e = e[k.traded_open(P)[e.t + 2, e.n] >= 5].reset_index(drop=True)
    t, n = e.t.to_numpy(), e.n.to_numpy()
    e["beta"] = k.event_beta(P, t, n)
    e = k.add_ear({**P, "TRC": P["C"].astype(float)}, e)
    for H in k.HORIZONS:
        e[f"y{H}"] = k.fwd(P, t, n, H, beta=e.beta.to_numpy())
    e["sue_r"], e["ear_r"] = k.prior_rank(e, "sue"), k.prior_rank(e, "ear")
    e["q"] = e.d.dt.to_period("Q")
    return e


def average_event_base(df, y):
    """Recode Miss and Beat so the intercept is the quarter's mean over ALL events (weighted effect coding).

    The middle quintiles get minus share/middle share instead of 0; each coefficient is then leg mean minus overall mean.
    """
    d = df[["d", "q", y, "miss", "beat"]].dropna().copy()
    share, middle = d.groupby("q")[["miss", "beat"]].transform("mean"), 1 - d.miss - d.beat
    for c in ("miss", "beat"):
        d[c] -= middle * share[c] / (1 - share.miss - share.beat)
    return d


def add_sector_labels(P, ev, e):
    """s5..s60: stock return minus its sector's (ex-self, equal weight), from the entry open to the exit close."""
    first = k.sector_ex_self({**P, "R": P["TRC"] / P["TRO"] - 1}, ev)       # entry day, open to close
    later = np.log1p(k.sector_ex_self(P, ev))                              # following days, close to close
    total, gaps = np.nancumsum(later, axis=0), np.cumsum(np.isnan(later), axis=0)
    t, n, T = e.t.to_numpy(), e.n.to_numpy(), len(P["dates"])
    for H in k.HORIZONS:
        z = t + 1 + H
        ok = z < T
        a, z = np.where(ok, t + 2, 0), np.where(ok, z, 0)
        ok &= gaps[z, n] == gaps[a, n]
        stock = P["TRC"][z, n] / P["TRO"][a, n] - 1
        sector = (1 + first[a, n]) * np.exp(total[z, n] - total[a, n]) - 1
        e[f"s{H}"] = np.where(ok, stock - sector, np.nan)
    return e


def add_largest(P, e, top=100, lag_days=90):
    """Flag the `top` largest announcers of each quarter by market cap known before the quarter began."""
    sh = duckdb.sql(f"""select symbol, cast(report_date as date) d, shares_outstanding::double so
        from '{DATA / 'stock_shares_outstanding.parquet'}' where shares_outstanding > 0 order by d""").df()
    sh["d"] = pd.to_datetime(sh.d)
    e["cap"] = np.nan
    for q, g in e.groupby("q"):
        t = int(np.searchsorted(P["dates"], np.datetime64(q.start_time, "D"))) - 1
        known = sh[sh.d <= pd.Timestamp(P["dates"][t]) - pd.Timedelta(days=lag_days)].groupby("symbol").so.last()
        e.loc[g.index, "cap"] = P["C"][t, g.n.to_numpy()] * g.symbol.map(known).to_numpy(float)
    e["largest"] = e.groupby("q").cap.rank(ascending=False) <= top
    return e


def add_scores(e):
    """Scores for all four signals. Every input is known by the close of d+1, before the entry open."""
    quintile = {c: np.minimum(np.floor(5 * (e[c] + 0.5)) + 1, 5) for c in ("sue_r", "ear_r")}
    s, r = quintile["sue_r"], quintile["ear_r"]
    both = s.notna() & r.notna()
    e["agree"] = (((s >= 4) & (r >= 4)).astype(float) - ((s <= 2) & (r <= 2))).where(both)
    e["miss"] = (s == 1).astype(float).where(s.notna())
    e["beat"] = (s == 5).astype(float).where(s.notna())
    e["sector"] = e.sector.replace("", np.nan)
    e["sue_sec"] = np.nan
    for _, g in e.groupby("sector"):
        e.loc[g.index, "sue_sec"] = k.prior_rank(g, "sue", min_n=SECTOR_MIN_N)
    e["five"] = e.sector.isin(FIVE_SECTORS)
    e["sue_five"] = e.sue_sec * e.five
    return e


def estimate(df, y, xs, coef, sign, min_n=100, recode=None):
    """core.report without its verdict, for every number that is not the primary test."""
    r = k.report(recode(df, y) if recode else df, y, xs, coef, sign, min_n=min_n)
    return {s: r[s] for s in ("primary", "confirm")}


def run(e, first, id_, name, sign, label, xs, coef, H, extra=(), recode=None):
    """One signal: primary test, all horizons, standard cuts, its own extras, then the first run's numbers."""
    y = f"{label}{H}"
    r = k.report(recode(e, y) if recode else e, y, xs, coef, sign)
    return {
        "id": id_, "name": name, "sign": sign, "horizon": H, "coefficient": coef, "regressors": list(xs),
        "primary": r["primary"], "confirm": r["confirm"], "verdict": r["verdict"],
        "horizons": {str(h): estimate(e, f"{label}{h}", xs, coef, sign, recode=recode) for h in k.HORIZONS},
        "bot72": estimate(e[e.bot72], y, xs, coef, sign, SUBSET_MIN_N, recode),
        "ex_technology": estimate(e[e.sector != "Technology"], y, xs, coef, sign, recode=recode),
        **dict(extra),
        "first_run": estimate(first, y, xs, coef, sign),            # core.event_frame, plain intercept
        "interpretation_choices": CHOICES["all"] + CHOICES[id_],
    }


def e01_sue_bench(e, first):
    """Higher seasonal SUE predicts a higher 20-day beta-adjusted return after a timing-safe entry."""
    x, semis = ["sue_r"], e.industry.fillna("").str.startswith("Semiconductor")
    return run(e, first, "E01", "Seasonal SUE benchmark", "positive", "y", x, "sue_r", 20, extra=[
        ("ex_semiconductors", estimate(e[~semis], "y20", x, "sue_r", "positive")),
        ("sector_ex_self_benchmark", {str(h): estimate(e, f"s{h}", x, "sue_r", "positive") for h in k.HORIZONS}),
    ])


def e02_sue_ear_agree(e, first):
    """When SUE and the announcement return agree, 60-day drift exceeds what the two ranks predict alone."""
    x = ["sue_r", "ear_r", "agree"]
    return run(e, first, "E02", "SUE and announcement-return agreement", "positive", "y", x, "agree", 60, extra=[
        ("sue_rank_control", estimate(e, "y60", x, "sue_r", "positive")),
        ("ear_rank_control", estimate(e, "y60", x, "ear_r", "positive")),
        ("agree_alone", estimate(e, "y60", ["agree"], "agree", "positive")),
    ])


def e04_big_miss(e, first):
    """Bottom-quintile SUE underperforms the base over 5 days, by more than top-quintile SUE outperforms."""
    x = ["miss", "beat"]
    asymmetry, base = {}, average_event_base
    for name, span in (("primary", k.PRIMARY), ("confirm", k.CONFIRM)):
        d = k.between(base(e, "y5"), span)
        b = k.fama_macbeth(d, "y5", x, "q")
        m, t, T = k.nw_t(-b.miss - b.beat)
        asymmetry[name] = {"coef_pct": round(100 * m, 3), "t": round(t, 2), "periods": T, "n": len(d)}
    return run(e, first, "E04", "Large-miss downside drift", "negative", "y", x, "miss", 5, recode=base, extra=[
        ("beat_leg", estimate(e, "y5", x, "beat", "positive", recode=base)),
        ("miss_size_minus_beat_size", asymmetry),
        ("miss_vs_middle_three_quintiles", estimate(e, "y5", x, "miss", "negative")),
        ("largest_100", estimate(e[e.largest], "y5", x, "miss", "negative", SUBSET_MIN_N, base)),
    ])


def e07_sector_relative_sue(e, first):
    """Within-sector SUE predicts 10-day sector-relative return more strongly in the five named sectors."""
    x = ["sue_sec", "sue_five"]
    return run(e, first, "E07", "Within-sector SUE, five named sectors", "positive", "s", x, "sue_five", 10, extra=[
        ("sue_sec_other_sectors", estimate(e, "s10", x, "sue_sec", "positive")),
        ("sue_sec_inside_five", estimate(e[e.five], "s10", ["sue_sec"], "sue_sec", "positive")),
    ])


def show(r):
    """Print one signal: verdict line, then every estimate in both samples."""
    print(f"\n{r['id']} {r['name']}: {r['verdict']} (sign {r['sign']}, H={r['horizon']}, coefficient {r['coefficient']})")

    def line(name, v):
        if "primary" in v:
            p, c = v["primary"], v["confirm"]
            print(f"  {name:<34}{p['coef_pct']:>8.3f}{p['t']:>7.2f}{p['periods']:>4}{p['n']:>7}   |"
                  f"{c['coef_pct']:>8.3f}{c['t']:>7.2f}{c['periods']:>4}{c['n']:>7}")
        else:
            for h, x in v.items():
                line(f"{name} H={h}", x)

    print(f"  {'':<34}{'PRIMARY %':>8}{'t':>6}{'q':>4}{'n':>7}   |{'CONFIRM %':>8}{'t':>6}{'q':>4}{'n':>7}")
    line("VERDICT TEST", r)
    for name, v in r.items():
        if isinstance(v, dict) and name not in ("primary", "confirm"):
            line(name, v)


def main():
    P, ev = k.load()
    e, first = [add_sector_labels(P, ev, add_scores(f)) for f in (frame(P, ev), k.event_frame(P, ev, first_run=True))]
    e = add_largest(P, e)
    results = [f(e, first) for f in (e01_sue_bench, e02_sue_ear_agree, e04_big_miss, e07_sector_relative_sue)]
    for r in results:
        show(r)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nevents {len(e):,} (first run {len(first):,}); wrote {RESULTS}")


if __name__ == "__main__":
    main()
