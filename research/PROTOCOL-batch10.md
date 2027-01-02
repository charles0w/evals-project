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
