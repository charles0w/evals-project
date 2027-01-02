# Batch 4: is the bot's trade the right shape for its model?

**Committed before any batch 4 result was computed.** Batches 1 to 3 had been read.

The bot's model predicts the next 5 sessions. Since January 2027 its paper trades buy one at-the-money monthly option and hold it until +50%, −30%, 25 calendar days, or 5 days before expiry. Nobody tested that exit. This batch asks one question that could change the bot, and one that could change how we judge it.

This is not a search for a signal. The entries are fixed: the shipped model's own calls.

## Data and entries

- Panel, universe (top 1,000 by dollar volume), events and model score exactly as in [`model_audit.py`](model_audit.py). Entry at the open of the second session after the announcement session.
- **Call:** p_up >= 0.55 buys a call. p_up <= 0.45 buys a put. Everything else is skipped.
- PRIMARY 2008-01-01 to 2022-12-31. CONFIRM 2023-01-01 to 2026-11-30, which overlaps the model's training years. An event needs 40 sessions of prices after entry.

## Option prices

There is no free option history, so prices are modelled. That is the main weakness of this batch.

- Black-Scholes, European, 3% interest, no dividends. Strike equals the entry price. Calendar-day time to expiry / 365.
- Expiry: the monthly (third Friday) closest to 35 days after entry, from 17 to 53 days out. This is the bot's own rule.
- Implied volatility = m x RV60. RV60 is the annualised standard deviation of the 60 daily log returns ending at the last close before entry, leaving out the announcement session's return. m is the median of atm_iv / RV60 over the bot's own option snapshots (`data/chain_snapshots.jsonl`), one number for everything. Implied volatility is kept between 10% and 200% and stays constant over the trade.
- Cost: buy at mid x (1 + s/2), sell at mid x (1 − s/2), with s = 4.5%. That is the median quoted spread of the monthly snapshots that pass the bot's checks, leaving out its nine default names.
- Exits are checked once a day at the close. The bot checks hourly, so real exits land closer to the limits.

## Trade shapes

| id | What |
|---|---|
| S0 | The bot today: +50% / −30% on the mid price, 25 calendar days, 5 days before expiry |
| S1 | Same option, sold at the close of the 5th session |
| S2 | Same option, no price exits: 25 calendar days or 5 days before expiry |
| S3 | S0 without the +50% limit |
| S4 | S0 with a strike 5% in the money |
| S5 | Shares instead, 5 sessions, 0.05% cost each way |
| S6 | Shares instead, 25 calendar days, 0.05% cost each way |

**Unit for every shape:** profit per share divided by the stock price at entry, so an option and the shares it controls are comparable. Return on premium is reported as well.

## Question 1: should the exit change?

For each of S1 to S4, take the paired difference from S0 on the same trades, average within each quarter, and compute the plain t-statistic over quarters with at least 10 trades. No Newey-West: batch 3 showed it runs high here.

**Change the bot only if** one shape has t >= 2.6 in PRIMARY (two-sided 5% over 4 tests), the same sign in CONFIRM, the same sign in every sensitivity case below, and the same sign on the bot's own 72 names in PRIMARY. If more than one passes, take the highest PRIMARY t. Otherwise leave it alone.

Sensitivity cases, one change at a time: implied volatility x 0.85; x 1.15; falling in a straight line by 15% of its value over the first 10 sessions; s = 10%; entry one session later.

## Question 2: which shape tells us soonest whether the model works?

Descriptive, so there is no pass mark. For each shape, the model's edge is its trades minus the same shape on **every** event in the same quarter (always calls, or always long shares), so a rising market is not mistaken for skill.

Report the mean edge, its plain t, and how many trades would be needed to detect it with 80% power at a two-sided 5% level, in PRIMARY and CONFIRM, and again at half the CONFIRM edge. Use the standard deviation of single trades after subtracting the quarter's all-events mean, then multiply by the ratio of the quarter-clustered to the unclustered variance.

## Checks

Put-call parity and a hand-worked example. A zero-drift simulated stock with implied equal to realised volatility must lose about the spread in every option shape. Two people build it separately from this page without seeing each other's numbers, and any gap is explained before the result is written.
