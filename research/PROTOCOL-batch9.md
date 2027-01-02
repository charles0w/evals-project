# Batch 9: do dips bounce in single stocks too?

**Committed on January 1, 2027, after batch 8 and before any of these books was computed.**

In batch 8, buying SPY after a two-day dip in an uptrend passed, with nine trades a year. That is too few to confirm on paper: it would take six years. If the reason is a general one (people who must sell quickly push the price too low), it should also show in single stocks, and there it would make thousands of trades. Published work says that short dips without news bounce, and that dips with news do not.

I have seen: batch 8 on seven funds, and the one-month reversal in batch 6, which had the wrong sign. I have not looked at any short-term reversal of single stocks in this data.

## Four tests

| id | What | Stocks | Cost per purchase or sale | Expected |
|---|---|---|---|---|
| V1 | The rule T5 of batch 8, on each stock by itself: in when RSI(2) closes below 10 and the close is above the 200-day average, out after a close above the 5-day average | the 1,000 of batch 6 | 0.05% | + |
| V2 | V1, but only quiet dips: no company filing (8-K, earnings reports included) became public in the 5 sessions up to and including the signal day | the same | 0.05% | + |
| V3 | Every week, on its last session: 5-session return minus the average of the sector. Buy the lowest fifth, sell short the highest fifth, hold until the next time | the same | 0.05% | + |
| V4 | V2 | rank 1,001 to 3,000, the universe of batch 7 | 0.15% | + |

- **Prices** for the rule are split-adjusted closes. A stock needs 200 closes in a row. The state is worked out from the first day on, whether or not the stock is in the universe, and it is bought only at the open right after the close at which it turned on, and only if it is in the universe and at least $5 as traded on that day. Returns include dividends, open to open.
- **Book (V1, V2, V4):** equal amounts each day in all stocks held, minus the average stock of the universe on that day, on days with at least 5 stocks. Every purchase and sale is charged, also those that only restore equal amounts. A stock that leaves the universe is sold.
- **Book (V3):** the level book of batch 6, weekly. Sectors with at least 10 values.
- **Result:** daily returns after costs are added up per calendar month. The judged number is the part that the universe's own monthly return does not explain, **after costs**, with its ordinary t. Before costs is reported too.
- **PRIMARY** January 2006 to December 2022, **CONFIRM** January 2023 to November 2026.

## Verdicts

This is the ninth batch, so the bar is higher than four tests alone would need.

- **PASS:** t of at least **3.0** after costs in PRIMARY, above zero after costs in CONFIRM, t of at least 2 without the best calendar year, and still above zero after costs when everything is bought and sold one session later.
- **LEAD:** t of at least 2.0 after costs in PRIMARY and above zero after costs in CONFIRM.
- **FAIL:** the rest.

For information: the same for dips *with* news, the average result of one trade against the universe and against SPY, trades a year, the cost at which the result falls to zero, and what an account that holds at most 10 such stocks, chosen at random, would have earned against SPY.

## What follows, decided now

A PASS goes into the bot's paper test next to the SPY rule, as a proposal. It would give enough trades to check the idea within a year. If V1 and V2 fail, the SPY rule stays what it is: one rule on one fund, with little behind it.

Two people compute everything separately. Companies that no longer trade are missing, which makes dips look better than they were: a stock that fell and never came back is not in the data. So a PASS has to be attacked with that in mind before it goes anywhere.
