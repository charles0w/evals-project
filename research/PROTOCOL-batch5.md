# Batch 5: the same question, on real option prices

**Committed before a single real option price was downloaded.** Batch 4 had been read.

Batch 4 asked whether the bot should sell after 5 sessions instead of waiting for +50%, −30% or 25 days. The answer was no, on modelled prices, and the referee showed that most of the 5-session lead came from the modelling. Alpaca, the bot's broker, has real option prices from February 2024. They give a cleaner test: if options are priced fairly, **no exit rule can beat another before costs**, so the built-in lead of batch 4 should be gone.

## What is already known

On modelled prices, the trades below give the 5-session exit a lead of +0.160% of the stock price (plain t 3.4 over 12 quarters), and +0.286% (t 2.0) on the bot's 72 names. The stock moves are the same ones, so this batch is not a fresh sample. Only the option prices are new. That is why the pass mark is higher.

## Trades

- The model's own calls from batch 4 with entry from 2024-02-15 to 2026-11-30: 5,134 trades, 436 of them on the bot's 72 names.
- Left out and counted: a stock split between 10 sessions before entry and 30 sessions after, and trades with no usable contract.

## Contract and prices

- Expiry as in batch 4: the monthly closest to 35 days out (Thursday when the Friday is a holiday).
- Strike: the one closest to the stock's opening price on the entry session, among contracts that traded that session, at most 3% away. A tie goes to the lower strike.
- All prices are Alpaca's daily bars, stock prices unadjusted. **Entry** is the option's average traded price (vwap) on the entry session. **Every later price** is the last trade of the session.
- Cost: pay entry x (1 + s/2), receive exit x (1 − s/2), s = 4.5%.
- A session without a trade has no price: no limit can trigger, and a timed exit waits for the next session with a trade. If none comes, the option is worth its exercise value at the close on expiry day, with no selling cost.

## Shapes and unit

S0 is the bot today, checked once a day at the close from the entry session on. S1 sells at the close of the 5th session, counting the entry session as the first. Profit per share divided by the stock's vwap on the entry session. Return on premium is reported too.

## Question 1: should the bot sell after 5 sessions?

Paired difference S1 − S0 on the same trades, averaged within each quarter, plain t over quarters with at least 10 trades.

**Recommend the change only if all of these hold:** t >= 3.1 (two-sided 1% with 11 degrees of freedom), a positive average on the bot's 72 names, and a positive average in each of these: leaving out any one quarter; entry one session later; only contracts with at least 10 trades on both the entry and the exit session; exit at the session's vwap instead of its last trade. Otherwise leave the bot alone and do not test this exit again on this data.

## Question 2: what does today's trade earn?

Descriptive. Average S0 result, in % of the stock price and of the premium, with its quarterly t, for all trades and for the 72 names. Also the real entry price divided by batch 4's modelled price (median and quartiles), and how often no usable contract was found.

## Checks before the real run

- Two people write it separately from this page. On a fake Alpaca that serves made-up prices, they must agree on every trade.
- When the fake prices come from batch 4's formula, the program must return batch 4's results for the same trades.
- The job only reads. It cannot place orders, and it publishes totals, never the downloaded prices.

## Added on January 1, 2027, after building and before any real price was downloaded

The rules above are unchanged. These notes make them exact.

- **The builders were not fully blind.** One of them accidentally saw part of the other's code while checking a running job. Their results from before that moment are byte for byte the same as after it, and the two builds agree on every trade.
- **Two limits of the rules.** A lead that comes from one quarter alone cannot reach t = 3.1, so "leaving out any one quarter" adds nothing. And +0.160% above is +0.161% when rounded properly.
- **One extra total, which cannot change the answer.** If option prices jump for a single day and come back, today's rule sells at bad moments and the 5-session exit gets a false lead. At jumps of up to 20% that passes t = 3.1 in about 12 of 100 fair markets, against 1 of 100 without jumps. The job also reports the lead when both exits happen one session after the signal, which removes that effect. If the main test passes and this total is near zero, treat the result as not passed.
- **Left-out trades.** A renamed stock keeps its old ticker in old options, so a few trades will count as "no contract".
- The program is `research/real_options.py` in [ai-trading-bot](https://github.com/charles0w/ai-trading-bot), and [`batch5_trades.py`](batch5_trades.py) makes its list of trades.
- **Dates.** Building batch 6 showed that the event dates used here are right in about 95% of cases from 2023 on (before 2023, which this batch does not use, only 76%). The list of trades stays as registered. The same trades on the corrected dates give a modelled lead of +0.166% (t 3.7) instead of +0.161% (t 3.4), so nothing hangs on it.
