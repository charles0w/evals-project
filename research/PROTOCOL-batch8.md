# Batch 8: six popular rules for the whole market

**Committed on January 1, 2027, before any of these rules was computed.**

Batches 1 to 7 pick stocks. The rules that people most often report success with do something else: they decide *when* to hold the market, or which fund to hold. They need one to four funds and a few trades a month, so a small account could follow them. This batch checks the best known ones, once, with their usual settings.

## Data

Daily prices and dividends of SPY (from 1996), TLT (2002), GLD (2004) and DBC (2006), and Treasury yields, all from `defeatbeta/yahoo-finance-data`. Returns include dividends. Cash earns the 3-month Treasury bill yield of the day before. A month-end rule decides at the close of the last session and trades at the next open. Cost: 0.02% of the value of each purchase or sale.

QQQ is not used (its series stops in September 2026), and foreign stocks are missing from the source, so the second and third rule differ from their originals in that.

## Six tests

| id | Rule | Usual settings | Compared with |
|---|---|---|---|
| T1 | Hold SPY while its month-end total-return index is above its average of the last 10 month ends, otherwise cash | 10 months (Faber) | SPY |
| T2 | Four equal slots: SPY, TLT, GLD, DBC. Each holds its fund if it beat cash over the last 12 months, otherwise cash | 12 months | the same four funds, a quarter each, reset monthly |
| T3 | Hold the one of SPY, TLT, GLD with the highest return over the last 12 months, or cash if it did not beat cash | 12 months (Antonacci) | the same three funds, a third each, reset monthly |
| T4 | SPY, TLT, GLD weighted by 1 / volatility of the last 60 sessions, reset monthly | 60 sessions, no borrowing | the same three funds, a third each, reset monthly |
| T5 | Buy SPY at the next open when the 2-day RSI closes below 10 and the price is above its 200-day average; sell at the next open after a close above the 5-day average; otherwise cash | RSI(2) (Connors) | SPY |
| T6 | Hold SPY only overnight, from the close to the next open; cash during the day | every session | SPY |

T6 trades at the close itself, which a small account can do with a market-on-close order.

## Judging

Monthly returns above cash are regressed on the comparison's monthly returns above cash. The result is the intercept, in % a month, with its ordinary t.

- **PRIMARY:** from the first month the rule can run to December 2022. **CONFIRM:** January 2023 to November 2026.
- **PASS:** t of at least **2.7** in PRIMARY (six tests, one-sided), above zero in CONFIRM, both after costs, and t of at least 1.5 with the settings on either side (T1 8 and 12 months, T2 and T3 9 and 15 months, T4 40 and 90 sessions, T5 entry at 5 and 15).
- **LEAD:** t of at least 2.0 in PRIMARY and above zero in CONFIRM, after costs.
- **FAIL:** the rest.

Many people use such rules to lose less in a crash and not to earn more. So the worst fall from a peak is reported beside that of the comparison held at the same average amount, for information.

Two people compute it separately before anything is written down. Expected: T1 to T3 lower the worst fall without a clear gain, and T6 dies from costs.
