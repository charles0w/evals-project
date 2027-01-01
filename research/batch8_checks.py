"""Attacks on the one rule that passed in batch 8: buying SPY after a two-day dip (T5). Chosen after the result, so not tests.

Every trade counts once. "above_usual" takes away what the same number of ordinary sessions earned while the fund was above its
200-day average. The rule was published in 2008, so 2009-2026 is the part that counts.

Run: SIGNAL_DATA_DIR=<folder with the parquet files> python batch8_checks.py [out.json]
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import batch8 as b

SPANS = {"1996-2008": ("1996", "2008-12-31"), "2009-2022": ("2009", "2022-12-31"), "2023-2026": ("2023", "2026-12-31"), "2009-2026": ("2009", "2026-12-31")}


def fund(symbol):
    d = duckdb.sql(f"""select cast(report_date as date) d, open::double o, close::double c from '{b.DATA / 'stock_prices.parquet'}'
        where symbol = '{symbol}' and close > 0 and open > 0 order by 1""").df()
    a = duckdb.sql(f"select cast(report_date as date) d, sum(amount::double) a from '{b.DATA / 'stock_dividend_events.parquet'}' where symbol = '{symbol}' group by 1").df()
    d, a = (x.assign(d=pd.to_datetime(x.d)).set_index("d") for x in (d, a))
    return d.assign(a=a.a.reindex(d.index).fillna(0.0) if len(a) else 0.0)


def trades(px, on, lag=1, price="o"):
    """One row per trade: bought `lag` sessions after the signal at the open (o) or close (c), sold the same way."""
    p, a, on, out = px[price].to_numpy(), px.a.to_numpy(), on.to_numpy(), []
    for e in np.where(on[1:] & ~on[:-1])[0] + 1:
        z = e + int(np.argmin(on[e:])) if not on[e:].all() else len(on)
        i, j = e + lag, z + lag
        if j < len(p):
            out.append((px.index[i], (p[j] + a[i + 1:j + 1].sum()) / p[i] - 1 - 2 * b.COST, j - i))
    return pd.DataFrame(out, columns=["day", "ret", "sessions"])


def score(T, usual):
    out = {}
    for name, (lo, hi) in SPANS.items():
        q = T[(T.day >= lo) & (T.day <= hi)]
        x = q.ret - usual * q.sessions
        out[name] = {"trades": len(q), "return_%": round(100 * q.ret.mean(), 2), "above_usual_%": round(100 * x.mean(), 2),
                     "t": round(x.mean() / x.std() * len(x) ** .5, 2), "winners_%": round(100 * (q.ret > 0).mean())}
    return out


def main(out="batch8_checks.json"):
    res = {}
    for s in ("SPY", "QQQ", "IWM", "MDY", "DIA", "TLT", "GLD"):
        px = fund(s)
        W = b.rsi2(px, px[["c"]].rename(columns={"c": "SPY"}), 10).SPY
        on = W.ffill().fillna(0.0) > 0
        day = ((px.o.shift(-1) + px.a.shift(-1)) / px.o - 1).fillna(0.0)
        calm = (px.c > px.c.rolling(200).mean()).shift(1, fill_value=False)
        usual = day[calm].mean()
        res[s] = {"usual_session_%": round(100 * usual, 3), "next_open": score(trades(px, on), usual)}
        if s == "SPY":
            res[s]["next_close"] = score(trades(px, on, 1, "c"), usual)
            q = trades(px, on).query("day >= '2009'")
            total, rng = np.r_[0.0, np.cumsum(np.log1p(day.to_numpy()))], np.random.default_rng(1)
            start = np.where(calm & (px.index >= "2009"))[0]
            start = start[start < len(px) - 40]
            n = q.sessions.to_numpy()
            luck = [np.expm1(total[x + n] - total[x]).mean() - 2 * b.COST for x in (rng.choice(start, len(n)) for _ in range(5000))]
            res[s]["luck_2009_2026"] = {"random_days_%": round(100 * float(np.mean(luck)), 2), "share_of_random_sets_as_good": round(float(np.mean(np.array(luck) >= q.ret.mean())), 4)}
        print(s, json.dumps(res[s]))
    Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
