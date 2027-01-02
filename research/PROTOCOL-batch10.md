# Batch 10: should the bot buy only cheap options?

**Committed on January 2, 2027, before any of these option prices was downloaded.**

The bot buys options. Batch 5 showed on real prices that its trades roughly break even, whatever the exit. This batch asks a different question: does it matter *which* options it buys? An option is called cheap here when the market expects less movement (implied volatility) than the stock has really shown over the past year. In published work this is the strongest sign of a good option to own (Goyal and Saretto 2009: about 18% of the price per month between the two ends, before costs). Later work finds that trading costs eat it, and that in large companies it may come from two days a month.

Costs are why it is tested as a **filter**. The bot pays the spread anyway. Choosing the cheaper options costs nothing extra.

## What is already known

- Batch 5: the results of 4,383 option trades of the bot on real prices. They were not split by cheapness, and will not be before this batch is done.
- The size of effect this test can see was worked out from stock prices of 2016 to 2022 only.

## Data

- **Stocks:** each calendar year the 300 US stocks with the highest median daily dollar volume of the year before, from the universe of batch 6. SPY is measured as well and never counted among them.
- **Prices:** Alpaca's daily bars, options and stocks, unadjusted. Every price is the average price of the session (vwap), for the option and for the stock.
- **Realised volatility:** standard deviation of daily log returns over the 252 sessions up to the signal session, without the session of each earnings report of the stock and the one after it, times the root of 252. At least 150 values. It comes from our own price panel.

## One observation

Every week has an **entry** session E: the first session on or after Wednesday. The **signal** session S is the one before it. The **exit** X is the next week's entry session. Entries from February 21, 2024 to November 18, 2026.

- **Expiry:** the monthly one closest to 35 days after E (Thursday when the Friday is a holiday), as in batch 5.
- **Left out beforehand:** a stock whose next earnings report was expected, as known on S, between S and five days after the expiry; a split between S and X; an ex-dividend day after E and up to X.
- **Strike:** the one closest to the stock's price on S, among strikes at most 3% away at which call and put both traded at least 10 times on S. A tie goes to the lower strike.
  Only strikes on a fixed grid are asked for, because Alpaca allows 200 calls a minute: multiples of 0.5 for a stock price below $25, of 1 below $100, of 2.5 below $200, of 5 from there on.
- Call and put must also trade at least 10 times each on E and on X. If not, the observation is left out and counted.
- **Implied volatility** on S: the volatility at which the Black-Scholes value of call plus put equals their price. The forward price comes from call minus put at the same strike, and must be within 3% of the stock price. Interest: the 3-month Treasury yield of S.
- **Result:** own the call and the put from E to X, and sell or buy shares once a day against the change of the stock: on every session from E to the one before X, minus delta shares at that session's stock price, where delta is the Black-Scholes delta of the pair at that price, with the implied volatility of S and the days that are left. The profit of options and shares together, divided by the price of the pair on E. No costs.

Owning both sides and hedging takes the direction of the stock out. What is left is whether the option was worth its price.

## Two tests

| id | Question | Number | Expected | Pass |
|---|---|---|---|---|
| **W1** | Are cheap options better to own than dear ones? | Each week with at least 60 observations: sort by log(realised / implied volatility) on S. Average result of the top third minus that of the bottom third | + | plain t over weeks of at least **3.0**, and every condition below |
| **W2** | Do options lose value over the weekend of the monthly expiry? | For each third Friday: the average result over all stocks of owning the pair from that Thursday's price to the price of the next Monday (Tuesday after a holiday), minus the same average over the other weekends that begin within 15 days before or after. One number a month, at least 60 observations on each side | - | plain t over months of at most **-2.8** |

For W1 all of these must hold too: above zero in each half of the weeks; t of at least 2 without the three best weeks; above zero without the weeks that touch August 1-9, 2024 or April 2-11, 2025; above zero when entry and exit are one session later; above zero within the bot's 72 stocks alone (weeks with at least 15 of them, top half minus bottom half).

Reported for information: the average result over all stocks (are options dear at all?) and the same for SPY; W1 per year; W1 with the implied volatility of S replaced by that of the session before S; the average implied minus realised volatility.

**What this can see:** W1, a difference of about 1.6% of the price per week, 8 times out of 10. A third of the published effect would be about that size.

## What follows, decided now

- **W1 passes:** the bot gets a proposal, paper only: buy a call only when the option is in the cheaper half of the stocks it could buy, and write down what it skipped.
- **W2 passes:** the bot gets a rule for the day: no purchase on the Thursday or Friday of the monthly expiry, wait until the Monday after.
- **Neither:** nothing changes, and these two questions are not asked again of this data.

## Checks before the real run

- Two people write the program separately from this page. On a fake Alpaca they must agree on every observation.
- In a fake market with fair options, noisy prices and days without trades, W1 and W2 must average about zero, with t beyond 3.0 in about 1 of 300 runs. In a fake market where dear options are overpriced by a known amount, the program must find that amount.
- The program only reads, cannot place orders, and shows totals, never prices. It runs once, started by the owner.

## Added on January 2, 2027, after building and before any of these prices was downloaded

The measurement and the pass marks above are unchanged. Three rules are added. Each can only make a yes harder. The notes after them say what was found before the run.

*Correction, written after the run: rule 2 does not make a yes harder. It allows a second try after "no answer".*

**Three added rules**

1. **Least amount of data.** W1 needs 50 weeks and W2 needs 12 months. With fewer, the result is "no answer", whatever the t.
2. **After "no answer"** the question may be asked again, with the same rules, once there are more months of prices. A "does not pass" stays final for this data.
3. **A W1 that passes changes the bot only if three checks hold too.** Each check must be at least half of W1, over at least 30 weeks: W1 with a model price when the exit was quiet, W1 with the implied volatility of another strike, and W1 with the cheapness of the week before. If one fails, the bot buys as before. It may only write down how cheap each option is, with bid and ask.

**Notes**

- **The check.** Two programs, written separately, agree on every W1 observation. They read W2 differently in two places. What counts: a pair needs 10 trades on the days W2 uses (S, Thursday, Monday), and a weekend without a Thursday session (7 of them) is left out and counted. W2 with 10 trades on E and X as well is shown next to it.
- **Expected report date:** 52 weeks after last year's report for the same quarter. A stock without one is left out (178 rows), and so is one whose report is late. A report that came out before the market opened on S counts as known.
- **Volatility:** when two sources give different days for one report, both are taken out.
- **How much can count.** Most companies report in the same weeks. So at most 106 of the 144 weeks can count, and 21 of the 33 months (never January, April, July or October, and not June 2025).
- **Thin trading is the biggest unknown.** In a fake market W1 keeps 79 weeks when a third of the rows is complete, 29 when a quarter is, 2 when a fifth is. That is why rule 1 exists. The run also shows how large a difference its weeks and months could find.
- **Fair fake markets.** W1 averages between -0.04% and about +0.2% a week, the latter when volatility moves, because pairs that stop trading are left out. W2 passes by luck in 1 to 2 of 100, not 1 in 200, because it has so few months. The average result of all options came out up to 1.4% a week too low, so a small minus there does not show that options are dear.
- **Wrong prices can look like W1.** An option price that stays 4% wrong for about 5 days, or events that only the market knew about, can lift W1 to its pass mark with every condition met. That is why rule 3 exists. In fake markets it cut the false passes from 33, 56, 95 and 12 of 100 to 0, 4, 4 and 0, and it kept all 100 of the large real effects and 49 of 54 smaller ones. It is weak against one case: when all options of a stock stay wrong for days, 34 of 53 false passes remain. Only quotes can settle that. For information the run also shows W1 against the stock's own past.
- **W2** is also shown as the number of months below zero. In 12 of the 21 months a holiday changes the length of a weekend it is compared with.
- **Small gaps.** Renamed stocks keep their old ticker in old options, so about 113 rows (0.5%) will probably find no strike. In about 15 rows a second source puts a report between S and X. They stay in.
- The program is `research/cheap_options.py` in [ai-trading-bot](https://github.com/charles0w/ai-trading-bot), and [`batch10_weeks.py`](batch10_weeks.py) makes its list: 22,702 rows, and 144 of SPY.
