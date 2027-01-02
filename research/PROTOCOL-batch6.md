# Batch 6: new data, few tests, one combined model

**Committed on January 1, 2027, before any return was linked to any of the new signals.** The signal tables were built by people who were not allowed to look at returns.

Two things are new. We have data that earlier batches did not have: every insider trade, every 8-K filing and every earnings call since about 2005, each with the time it became public. And building them showed that **24% of the earnings dates we used before 2023 were wrong**, mostly a week late. So the earlier event tests are run again on the right dates.

What to expect: published signals earn about 0.04% a month after costs in large stocks, and combinations about 0.2%. Most of these tests will fail.

## Data

- `panel2.py` makes the second version of the panel (one column per company, broken returns repaired) and of the event table (the 8-K with the results, item 2.02, timed to the second). Universe: the 1,000 US stocks with the highest dollar volume of the year before, at least $5 as traded. Companies that no longer trade are missing, as before.
- Signal tables: one row per stock and session s, public at least 30 minutes before the open of s+1, bought at that open.
- **PRIMARY** runs to December 2022. It starts in the first month with at least 300 stocks that have a value, not before January 2006. **CONFIRM** is January 2023 to November 2026.

## How a signal becomes a number

`signals/book.py`. **Level** signals: on the last session of each month, sort the tradable stocks that have a value; at the next open buy the top fifth and short the bottom fifth in equal amounts, and hold without touching until the open after the next month end. Ties are broken at random, once. **Event** signals: hold every stock with an event in the last K sessions, equal amounts each day, against the average stock of the universe, on days with at least 5 such stocks.

Daily open-to-open returns are added up per calendar month. The result is the part of the monthly return that the universe's own return does not explain: the intercept of a straight line, with its ordinary t. Cost: 0.05% of the value of each purchase and sale. "Within sector" means the percentile rank among stocks of the same sector, for sectors with at least 10 values. Every test also reports the long side alone against the universe, because a small account cannot easily short.

## Part A: the earlier event tests on the right dates

The old scripts, unchanged, on the new panel and events: E01 to E08, N01 to N04, S1 to S6, C1 to C3, and the audit of the bot's model (top minus bottom fifth of its score within each quarter, 5 sessions). Same definitions, signs and horizons. Judged on the plain t.

## Part B: level signals, held a month

| id | Signal | Expected |
|---|---|---|
| B1 | `share_growth`, within sector: companies that issue shares | - |
| B2 | `operating_profitability`, within sector | + |
| B3 | Average of four within-sector ranks: `operating_profitability`, minus `share_growth`, minus `accruals`, minus `asset_growth`. At least three known | + |
| B4 | `similarity` of this year's earnings call to last year's, within sector | + |
| B5 | Average of the within-sector ranks of `tone_mgmt` and `numbers_share`: positive and specific | + |
| B6 | `tone_gap`, within sector: answers more upbeat than the script | - |
| B7 | Dividend month: stocks with `div_month` = 1 against other stocks that had an ex-date in the last 12 months | + |
| B8 | Among the 500 members with the highest dollar volume over the last 252 sessions: `mom_12_1` divided by the standard deviation of daily returns over the same sessions | + |

An account value is used for 30 sessions after its last row (the table repeats it every month while it is valid), a call value for 100.

## Part C: events

| id | Event | K | Expected |
|---|---|---|---|
| C1 | `overdue`: 5 sessions past last year's date and still no report | 10 | - |
| C2 | Calendar rotation. The same fiscal quarter's last three reports fell on the same weekday and the same week of the month (for example the third Thursday). That gives this year's date. Buy if it is at least 2 days earlier in the month than the average of the three, short if at least 2 days later. Row: 3 sessions before the predicted day | 5 | + |
| C3 | `opportunistic_buy_usd`: a purchase by an insider without a fixed yearly pattern | 60 | + |
| C4 | First reporters: among all expected reports of a calendar quarter, the first quarter of them. Row: 5 sessions before the expected day | 6 | + |

Placebo for C3: the same events moved 126 sessions later.

## Part D: everything together

Fitted every January on earlier data only. Signals are turned into ranks between -0.5 and 0.5 within each date, unknown = 0.

- **D1, ridge, monthly.** Target: rank of next month's return. Signals: from accounts `share_growth, operating_profitability, gross_profitability, accruals, asset_growth, earnings_yield, cash_flow_yield, sales_growth, d_margin, f_score_partial`, and the latest `eps_sue` and `rev_sue` (65 sessions); from calls `tone_mgmt, tone_answers, d_tone_mgmt, d_tone_answers, uncertainty, similarity, numbers_share, no_answer, tone_gap`; from prices `mom_12_1, mom_6_1, reversal_1m, overnight_12m, intraday_12m, same_month, max5, idio_vol_60d, beta_252d, near_high, illiquidity, div_month`; from insiders `net_buy_ratio_90d, n_buyers_30d` (260 sessions); and `days_shift` (65 sessions). Training from January 2006, first prediction January 2012, one month left out between training and prediction. Penalty from 10, 100, 1,000, 10,000, 100,000, by rank correlation over the last 24 training months after fitting on the months before them.
- **D2, boosted trees, monthly.** Same inputs and dates. scikit-learn's HistGradientBoostingRegressor, max_depth 3, learning_rate 0.05, max_iter 200, min_samples_leaf 200, l2_regularization 1, random_state 0, no early stopping.
- **D3, the bot's own job.** One row per earnings event, entry at the open of the second session after the announcement day. Target: 5-session return minus beta times SPY, winsorized at 1% and 99% of the training rows. Signals, as ranks among events of the previous 91 days: `sue, rev_sue, ear, post_earnings_return, mom_12_1, mom_6_1, realized_vol_20d, near_high, tone_mgmt, d_tone_answers, net_buy_ratio_90d, days_shift, share_growth, operating_profitability`, each with its latest value known before entry. Ridge as in D1, first prediction 2010. Result: top minus bottom fifth within each quarter, plain t over quarters. 20 sessions reported as well.

## Verdicts

The 27 earlier tests, the reruns and these 15 add up, so one in twenty is far too easy.

- **PASS:** t of at least **3.3** in PRIMARY with the expected sign, the same sign in CONFIRM, above zero after costs in both, t of at least 2 when the best calendar year is left out, when everything is bought one month (level) or one session (event) later, and after also removing the universe's size, momentum and volatility books.
- **LEAD:** t of at least 2.0 in PRIMARY with the expected sign, the same sign in CONFIRM, above zero after costs in both. A lead goes into a forward test on paper, and nothing else. By luck alone we expect about one.
- **FAIL:** the rest.

Size, momentum and volatility books: level books on dollar volume over 252 sessions, `mom_12_1` and `idio_vol_60d`.

## Part E: popular claims, for information

Things people often recommend, run on the same engine. They have weak support in large stocks, so they **cannot pass**. One with a t beyond 3.3 in PRIMARY and the same sign in CONFIRM may join the forward test.

Level, one month: `overnight_12m` (+), `same_month` (+), `reversal_1m` (-), `near_high` (+), `idio_vol_60d` (-), `max5` (-), `earnings_yield` (+), `f_score_partial` (+), `net_buy_ratio_90d` of insiders (+), `cong_net_members_90d` of Congress (+), `breadth_change` of funds (+). Event, K = 60: `cluster` of insiders (+), `ceo_cfo_buy_usd` (+), `cong_buy_usd` above zero (+), `exec_leaves` (-), `buyback_announced` (+), `impairment` (-), `analyst_sue` in the top fifth of the last 91 days (+). SPY alone: the day before a scheduled Fed decision, and the last session of the month plus the first three, each against all other days.

## Checks

Two teams work separately. Team 1 uses `book.py`. Team 2 writes its own engine from this page and does not see team 1's code or numbers. A referee explains every gap before a result is written, then attacks whatever passed or leads. On pure noise `book.py` gives t beyond 2 in about 4.5% of 840 runs and beyond 3 in about 0.6%, and it finds a planted signal.
