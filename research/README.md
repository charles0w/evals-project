# Signal research, December 2026

We looked for trading signals that could improve [ai-trading-bot](https://github.com/charles0w/ai-trading-bot), wrote down how we would judge them, and then tested 27. **None passed.** One reached "weak", and it does not survive a stricter t-statistic.

The bot trades a known idea: stocks keep drifting after an earnings surprise. In 63,000 earnings events at large US companies since 2008, we did not find that drift in a form this bot could trade.

## What we found

**1. Most of the move is over before the bot arrives.** Rank companies by earnings surprise and compare the best with the worst, 2008-2022, market moves removed:

| Window | Best minus worst | t |
|---|---|---|
| 20 sessions ending two days before the print | +1.4% | 6.1 |
| the announcement itself | +2.3% | 15.3 |
| **5 sessions starting two days after: the bot's horizon** | **+0.1%** | **0.7** |
| 20 sessions starting two days after | +0.3% | 0.8 |
| 60 sessions starting two days after | +0.6% | 1.1 |
| check: same scores, random later dates, 20 sessions | +0.1% | 0.9 |

Nobody can trade the first row, because it needs the surprise before it is announced.

**2. The shipped model's edge does not hold outside 2023-2026.** Its favorite stocks beat its least favorite by 0.78% over five days (t = 3.9, or 2.9 without the correction described below) in 2023-2026, the period it was trained on, and lost by 0.30% (t = -1.6) in 2008-2022. It is not simply reciting its training rows: 96% of the recent events are companies outside the default training list, and it did better on those (+0.80%) than on the listed ones (+0.25%, t = 0.6). It learned a tilt that paid in those years. We cannot tell overfitting from a change in the market.

**3. On live calls the model ties "always say up".** 53.2% each, on the same 111 rows.

**4. The options are not unusually expensive after earnings, just expensive to trade.** Implied volatility was above the stock's own usual post-print level in 94% of 127 cases. That sounds damning until you check ordinary days, when the same yardstick gives 89%. It is the normal premium in option prices. The spread is the real problem: a 12% median quote. In the 52 cases we could follow, the stock had to move about 1.7% in five days to break even, 28 made money after the full spread, and the average gain was 11% with a range of -8% to +28%. That is too few to call either way.

## Results

"Expected" is the sign written down before testing. PASS needed t of 2.8 (first 18) or 2.9 (the rest) in the first period, and the same sign in the second. WEAK needed 2.0.

**The t-statistics run high.** The registered method (Newey-West, 4 lags) is too generous with this few quarters: on pure noise it clears 2.8 about three times as often as it should. A fair pass mark would have been about 3.3 to 3.5. The plain t in brackets has no such problem. On it, the one WEAK result (E03) is -1.66, so treat it as a fail too.

| | Signal | Expected | 2008-2022 | t (plain t) | 2023-2026 | t (plain t) | Verdict |
|---|---|---|---|---|---|---|---|
| E01 | Earnings surprise (the bot's core idea) | + | +0.29% | +0.82 (+1.02) | +0.14% | +0.30 (+0.36) | FAIL |
| E02 | Surprise and price reaction agree† | + | -0.15% | -0.75 (-0.65) | -0.24% | -0.80 (-0.75) | FAIL |
| E04 | Big misses keep falling† | - | +0.02% | +0.37 (+0.37) | +0.04% | +0.82 (+0.44) | FAIL |
| E07 | Sector-ranked surprise pays more in five named sectors* | + | +0.16% | +0.87 (+0.91) | -0.38% | -0.98 (-0.83) | FAIL |
| E03 | Lottery-like stocks fade after the print | - | -0.40% | -2.12 (-1.66) | -0.06% | -0.20 (-0.17) | WEAK |
| E08 | Unexplained announcement volume | + | +0.30% | +1.45 (+1.42) | +0.56% | +1.48 (+1.26) | FAIL |
| N01 | Gap holds + heavy volume + momentum† | + | +0.03% | +0.63 (+0.65) | +0.04% | +1.08 (+0.53) | FAIL |
| N02 | Good news, skipping lottery stocks† | + | +0.04% | +0.48 (+0.45) | -0.11% | -0.92 (-0.62) | FAIL |
| E05 | Twelve quarters of surprise history‡ | + | -2.12 IC x100 | -1.79 (-2.19) | -1.03 IC x100 | -0.54 (-0.62) | FAIL |
| E06 | Later-reporting peers confirm | + | +0.07% | +0.35 (+0.41) | -0.13% | -0.55 (-0.32) | FAIL |
| N03 | Surprise pays more when a firm's surprises persist* | + | -0.09% | -0.66 (-0.56) | +0.21% | +1.74 (+0.92) | FAIL |
| N04 | Reaction matches the last three | + | -0.28% | -0.98 (-1.32) | -0.12% | -0.44 (-0.38) | FAIL |
| D01 | 12 months of announcement reactions | + | +0.16% | +0.79 (+0.84) | +0.48% | +2.06 (+1.49) | FAIL |
| D02 | One-month return x turnover† | + | -0.05% | -1.01 (-0.76) | -0.14% | -1.98 (-1.52) | FAIL |
| D03 | Residual momentum | + | +0.63 IC x100 | +0.92 (+0.83) | +1.71 IC x100 | +0.97 (+0.89) | FAIL |
| D04 | Four-part short-term composite | + | -0.09% | -0.18 (-0.17) | +0.06% | +0.09 (+0.09) | FAIL |
| M01 | Volatility-scaled exposure | + | +0.14 Sharpe | +1.16 (+1.16) | -0.24 Sharpe | -2.12 (-2.12) | FAIL |
| S1 | Surprise pays after day 5 | + | +0.25% | +0.95 (+1.12) | +0.22% | +0.56 (+0.59) | FAIL |
| S2 | Past winners fade after the print | - | -0.58% | -2.62 (-2.55) | +0.29% | +1.07 (+0.90) | FAIL |
| S3 | Surprise pays more near the 52-week high* | + | -0.09% | -0.13 (-0.14) | -0.49% | -0.61 (-0.53) | FAIL |
| S4 | Last quarter's reaction reverses | - | +0.14% | +0.91 (+1.06) | +0.11% | +0.80 (+0.63) | FAIL |
| S5 | Surprise pays more on crowded days* | + | +0.13% | +0.17 (+0.20) | +1.31% | +1.77 (+1.00) | FAIL |
| S6 | Drift arrives overnight | + | +0.03% | +0.35 (+0.25) | +0.29% | +1.86 (+1.49) | FAIL |
| C1 | Average of ten signals, equal weight | + | +0.65% | +1.63 (+1.95) | +1.03% | +1.33 (+1.69) | FAIL |
| C2 | Ridge model, walk-forward | + | +0.36% | +0.69 (+0.75) | +1.21% | +1.25 (+1.41) | FAIL |
| C3 | Boosted trees, walk-forward | + | +0.20% | +0.36 (+0.45) | +0.89% | +1.23 (+1.25) | FAIL |
| O01 | Rich options after the print do worse (pilot, 52 events) | - | n/a |  | rank corr. -0.28 |  | FAIL |

Unmarked rows are top-ranked minus bottom-ranked, after removing market moves. Rows marked * measure how much one signal *strengthens* another. Rows marked † have their own units. IC is a rank correlation, and M01 is a change in Sharpe ratio. ‡ The E05 model found nothing to use and predicted a constant every year, so its number is just minus the rank correlation of the latest surprise alone. Full definitions are in [`results/`](results/).

D02 (2019 to 2026) and D04 (2022 to 2026) start later because their source papers' data ends there, so their two columns overlap. C2 and C3 start in 2010 because they need training history.

**On the bot's own 72 names** (about 57 events a quarter, descriptive only, and chosen in 2026, so their history flatters them): the surprise signal E01 gives +0.89%, then -1.10%. Big misses (E04) give -0.30% (plain t = -2.2), then -0.12% (-0.3). The lottery fade (E03) has the wrong sign in both periods.

**Is "none passed" just a weak test?** Partly. A true effect over 20 days had to be about 0.4% to 2.2%, depending on the signal, to have even a coin-flip chance of passing. For the earnings surprise the figure is about 1.0%. Its 95% range is -0.4% to +1.0%, so we cannot rule out the +0.8% one study reports. We can rule out much more than 1%.

## Patterns across the research

Sources, and how carefully each was checked, are in [`EVIDENCE.md`](EVIDENCE.md).

- **The first days after a print offer little.** One study of S&P 500 names measured 1.1 points overnight and 0.26 over the next five days. Two others found about zero for those five days. We found 0.06%.
- **Longer holds are disputed.** The same S&P 500 study found +0.78 points over 20 days, and another found +2.0 over 60 days above $10 billion. Our 60-day numbers are +0.56% (t = 1.1) before 2023 and +1.49% (t = 2.0) after.
- **Option costs are the bigger obstacle.** Papers and community post-mortems agree, and the bot's own quotes show wide spreads.
- **LLMs describe better than they predict.** Studies that rule out look-ahead find little stock-picking skill after a model's training cutoff. Our analyst fits but proves little: it is one model, one prompt and 40 calls on 19 reports.
- **Averaging signals is the usual advice, and it did not help here.** The ten-signal average reached t = 1.6, below two of the single signals.
- **A hit rate needs a baseline, and a backtest needs a count of how many were tried.**

## Batch 4: should the bot sell differently?

The bot's model predicts five sessions ahead, but its paper trades can run for 25 days. So we asked whether another exit would suit it better, on 37,000 of the model's own calls since 2008. Option prices are modelled from each stock's volatility and the bot's own quotes. [Rules](PROTOCOL-batch4.md), fixed first. [Full numbers](results/batch4.json).

**Answer: leave it alone.** A change needed a plain t of 2.6 in 2008-2022 and the same sign in every other check.

| Instead of today's exit | 2008-2022, % of stock price per trade | t | 2023-2026 | t | |
|---|---|---|---|---|---|
| Sell after 5 sessions | +0.08 | 1.2 | +0.16 | 4.6 | FAIL |
| No stop, no profit limit | -0.15 | -1.0 | -0.07 | -0.3 | FAIL |
| No profit limit | -0.10 | -1.4 | -0.05 | -0.5 | FAIL |
| Strike 5% in the money | -0.16 | -3.2 | -0.11 | -1.3 | FAIL, worse |

**The 4.6 is less than it looks.** The referee kept every real price move but let a coin decide its direction, which removes all skill. Selling after five sessions still "won", by +0.13 in 2008-2022 and +0.09 in 2023-2026, and it reached t = 2.6 in 40 of 100 such worlds. So most of its lead comes from how the option prices were modelled, and our own pass mark was too easy for it. One quarter, 2020 Q2, supplies two thirds of its 2008-2022 lead. Only real option prices can settle it.

**Correction.** The rules page says there is no free option history. There is: [Alpaca](https://docs.alpaca.markets/docs/historical-option-data), the bot's own broker, has it from February 2024. I found that after the results were in, so it is the next test and not part of this one.

**What to expect from the paper account.** On modelled prices, today's trade wins about 38% of the time and loses 2% to 5% of the money paid, on average. The model's picks did slightly worse than buying the same option on every company that reported, in all seven trade shapes and both periods. None of those gaps is clear of luck (t between -1.8 and -0.3).

**How many paper trades would prove the model works?** More than we will ever have. The counts run from 15,000 to 360,000 trades, and the bot's 72 names give about 165 a year. They also swing widely with small changes in definition, so do not rank the shapes by them. The paper account shows that the machinery works. It cannot show that the model does.

**Run again on the right earnings dates** (see batch 6: a quarter of the dates before 2023 were wrong): the same answer. Selling after 5 sessions gets t 1.4 in 2008-2022, and nothing else gets above zero. [Numbers](results/batch4_right_dates.json).

Two people built this without seeing each other's numbers. Model score, entry price, expiry and volatility matched on all 37,083 trades they both had. Two small differences in reading the rules explain every gap between them.

## Batch 6: new data, the right dates, one combined model

Three things were new: every insider trade, company filing and earnings call since about 2005 with the time it became public; the right earnings dates; and a model that uses all signals at once. Fifteen new tests and 22 reruns in the 1,000 most traded US stocks. [Rules](PROTOCOL-batch6.md), fixed first. [Numbers](results/batch6.json). [What two attackers found](results/batch6_attacks.json).

**Nothing passed.** A pass needed t = 3.3 before 2023, the same sign after, and a profit after costs. Five reached "lead" (t = 2.0), which means worth watching and nothing more:

| Lead | To 2022, % a month | t | 2023-2026 | t | What the attackers found |
|---|---|---|---|---|---|
| B3: four account figures together | +0.54 | 2.6 | +0.52 | 0.9 | Holds, but most of it was earned in 2021-22 |
| B5: positive, specific earnings calls | +0.27 | 2.6 | +0.28 | 1.1 | Holds in the smaller stocks only, where costs eat most of it |
| B1: companies that issue shares do worse | -0.47 | -2.3 | -0.50 | -0.8 | All of it comes from 2021-22. Contained in B3 |
| B8: momentum divided by risk | +0.73 | 2.2 | +0.91 | 1.0 | Is ordinary momentum. Lost 45% in its worst year |
| S5: more drift on crowded reporting days | +1.17* | 2.0 | +0.67* | 0.5 | Falls below 2 when either of two data faults is repaired |

\* Slope, not a return. In money, the top fifth beats the bottom fifth by 0.3% a trade before costs.

- **Buying only the good side did not beat SPY** for any of the four books: between 0.00% and 0.04% a month after costs up to 2022, and less than SPY after that for three of them. The gains need short positions in about 150 stocks.
- **The combined models found nothing new.** A ridge model and boosted trees on 36 signals have t = 1.7 and 1.4. After taking out size, momentum and volatility, both are zero.
- **Retraining the bot's model did not fix it.** With 14 signals and a fresh fit every January it worked until 2022 (t = 2.6) and then pointed the wrong way (-1.1).
- **The bot's own model looks worse on the right dates.** In 2008-2022, its favorites lost to its least favorites with t = -2.4 (it was -1.4 on the old dates).
- **The wrong dates hid things. They did not invent a winner.** The surprise signal E01 is still missing (plain t 1.0 before, 1.1 now). Fading past winners (S2) grew from -2.6 to -3.3 but still flips after 2022.
- **The nearest miss is buybacks.** Stocks that announce one beat the average by 0.36% a month for 60 sessions (t = 3.2, then 1.2). It was listed as information only, so it cannot pass here. Batch 7 tests it on other stocks.
- **How much of this is luck?** With 57 results, the best one reaches t = 3.3 by luck alone in 4% to 9% of runs. But luck gives two results above 2, and we have 14. Something is there, mostly a few known effects seen from several sides, and too small to live on.

Two teams built every new test without seeing each other's numbers, and a referee found the line of code behind every gap. One verdict changed (C1, late reporters, from lead to fail).

## Batch 8: when to hold the market instead of which stock

Six rules that people often report success with, each with its usual settings, on funds and 20 to 30 years of prices. [Rules](PROTOCOL-batch8.md), fixed first. [Numbers](results/batch8.json). The gain is what remains after taking out the market's own return and costs.

| | Rule | To 2022, % a month | t | 2023-2026 | t | |
|---|---|---|---|---|---|---|
| T1 | Hold SPY only above its 10-month average | +0.25 | 1.9 | -0.20 | -0.7 | FAIL |
| T2 | 12-month trend on stocks, bonds, gold, commodities | +0.11 | 1.2 | +0.15 | 0.9 | FAIL |
| T3 | Hold the strongest of stocks, bonds, gold | -0.03 | -0.1 | +0.35 | 0.6 | FAIL |
| T4 | Weights by calmness ("risk parity") | +0.05 | 1.1 | +0.08 | 0.8 | FAIL |
| **T5** | **Buy SPY after a two-day dip in an uptrend, sell on the bounce** | **+0.31** | **3.4** | **+0.20** | **1.2** | **PASS** |
| T6 | Hold SPY only overnight | -0.42 | -3.2 | -0.55 | -1.7 | FAIL, costs |

**T5 is the first rule here to pass, and it is smaller than it looks.** It was published in 2008, tuned on the years before. In 1996-2008 a trade earned 0.65% more than the same number of ordinary days. Since 2009 it earns 0.24% more (152 trades, t = 1.8), and for 2010-2022 alone the monthly figure has a t of only 0.8.

In its favor: it is above zero in every period and on all five US stock funds (they move together, so that is not five proofs), it works when bought a few hours later, and random days do as well only 1% of the time. [Checks](results/batch8_checks.json), chosen after the result.

It trades about nine times a year and is in the market 11% of the time. So it cannot replace SPY, which earned more. It may be a small extra, and it is cheap enough to try on paper. But proof is far away: with the gain it has had since 2009, it takes about 180 trades, some 20 years, before it stands out from luck. (I first wrote 55 trades and six years, also in the rules of batch 9. That was wrong: it counted the whole gain of a trade, not the part above a normal stretch.)

T1 did what its fans say: the worst fall was 24% instead of 55%. It did not earn more for it.

Two people computed all six separately. Every number agrees.

## Batch 9: do dips bounce in single stocks too?

If T5 works for a general reason, it should show in single stocks, and there it would trade thousands of times a year. So we ran the same rule on every stock. [Rules](PROTOCOL-batch9.md), fixed first. [Numbers](results/batch9.json). In % a month against the average stock:

| | What | To 2022, before costs | t | After costs | t | 2023-2026, after costs | |
|---|---|---|---|---|---|---|---|
| V1 | Every dip, 1,000 most traded stocks | +0.46 | 2.5 | -0.33 | -1.8 | -0.46 | FAIL |
| V2 | Only dips without a company filing | +0.50 | 2.7 | -0.29 | -1.6 | -0.49 | FAIL |
| V3 | Weekly losers against winners of the same sector | +0.92 | 3.8 | +0.25 | 1.0 | +0.09 | FAIL |
| V4 | V2 in the next 2,000 stocks | +0.20 | 1.0 | -2.06 | -10.6 | -1.74 | FAIL |

**The bounce is real and too small to trade.** It pays about 0.03% per purchase or sale, and trading a stock costs 0.05% or more. An account with ten such stocks would have earned less than SPY in almost every draw.

Two things fit the explanation that people who must sell fast push the price too low. Dips that follow company news did not bounce up to 2022 (-0.23, t = -1.2), while quiet ones did. And SPY, where a trade costs almost nothing, is the one place where something is left. That makes T5 a little more believable. It does not make it bigger.

Two people computed it separately. All verdicts agree, and no result differs by more than 0.07.

## What to do with the bot

1. **Do not fund it.** On this evidence it fails the go-live gate in its own plan. If you want a second opinion on the core idea, rerun E01 on data that includes delisted companies.
2. **Keep it running on paper.** Since January 1 it needs no AI key and can place its own paper trades. That collects an honest record. It is not a reason to expect a profit.
3. **Grade against the market, not against zero.** Score each call on the stock's return minus SPY's, beside an "always up" line.
4. **Score in shares first.** Buy an option only when the predicted move beats that contract's break-even.
5. **Fix the logging before judging the LLM.** Only 1 of its 40 calls was both inside the strategy's window and above its own trade threshold. See [error-analysis](../knowledge-base/error-analysis.md).
6. **Try a different job for the LLM.** Have it answer 15 to 25 fixed yes/no questions about the earnings release, and let a small model learn which answers matter. This is an experiment, not a proven fix.

### Worth logging on paper, not trading

We have now looked at everything up to 2026, so only calls logged from 2027 on can confirm these. That is slow: even if the first two are as strong as they look, confirming them takes about 7 and 10 years of earnings seasons.

| Lead | Why it is still interesting | Why it is not a signal |
|---|---|---|
| Hold the surprise signal 60 days | +1.49% since 2023, in line with one published study | Only 15 quarters, where a t of 2.0 turns up by luck about 15% of the time. +0.56%, t = 1.1 before that. Not our registered horizon |
| Ten-signal average (C1) | Right sign in both periods | t = 1.6. An early version showed 2.2, and that was a bug. Share trading costs would take little of it, and option spreads all of it |
| Rich options do worse (O01) | Rank correlation -0.28 on the bot's own quotes | 52 events, and the interval includes zero |
| Past winners fade after the print (S2) | t = -2.6 before 2023 | The sign flipped after 2023 |
| Lottery-like stocks fade (E03) | t = -2.1 before 2023 (plain t -1.7), with a published mechanism | Only appears after controlling for volatility, wrong sign on the bot's names, and the direct test of using it as a filter (N02) failed |

## How far to trust this

- **"We did not find drift" is not "there is no drift".** The data leaves out delisted companies. That flatters buy-and-hold results, but it can *hide* a best-minus-worst effect, because the worst companies are the ones missing. A reviewer added four failed low-surprise stocks per quarter to the main test, and it rose from +0.3% to between +0.7% and +0.9%. This should be rerun on data that includes delisted companies before anyone calls the idea dead.
- **Many dates before 2023 were wrong in batches 1 to 4.** They were inferred from SEC filings. I first wrote that 9% are off by more than a day. The exact filing times say 24%, mostly a week late. Batch 6 runs the event tests again on the right dates. The table above shows the old numbers.
- **The surprise measure is year over year**, not against analyst forecasts. About 18% of the newest quarter's earnings are recorded as exactly 0.00, which looks like a placeholder. Dropping them does not change E01.
- **Every test except the O01 pilot was rebuilt blind** by a second agent. That led to about 20 corrections, listed in the results files. First-run numbers are kept there for E01 to E08 and N01 to N04. A final reviewer then rebuilt E01 and the model audit from scratch and matched them exactly. Two changed a verdict: a price filter that peeked at future splits (E03, FAIL to WEAK) and a sign error that briefly made the composite look like a lead (C1, WEAK to FAIL).
- **One check in the protocol was badly designed.** It asked for random dates for the same stock. Drawn from the whole sample, those dates often fall *before* the print, which leaks the future and produced a false +0.4%. The table above uses only later dates.
- **One number from the ledger audit looks good and should not be trusted.** Reconstructing the calls lost in the outage gives +1.5% versus SPY. It is one season, 69 events and 95% "up" calls. Together with the live calls it is +0.8%, with a range of -0.2% to +1.8%.
- **Reddit, X and YouTube are thinly covered.** Reddit and X refuse automated reading, and no video was watched.

## Reproduce it

```bash
pip install "evals-project[research] @ git+https://github.com/charles0w/evals-project"
# Download the parquet files from huggingface.co/datasets/defeatbeta/yahoo-finance-data into $SIGNAL_DATA_DIR
export SIGNAL_DATA_DIR=... SIGNAL_OUT_DIR=...
cd research/signals
python panel.py          # build the point-in-time panel (needs about 6 GB of memory)
python checks.py         # shuffled labels and a planted signal
python test_pead.py      # then test_attention, test_history, test_cross_section, test_community
python test_combined.py <ai-trading-bot> ; python test_options.py <ai-trading-bot>
cd .. && python ledger_audit.py <ai-trading-bot> ; python model_audit.py <ai-trading-bot> ; python batch4.py <ai-trading-bot>
```

| File | What |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md), [`batch 2`](PROTOCOL-batch2.md), [`batch 3`](PROTOCOL-batch3.md), [`batch 4`](PROTOCOL-batch4.md) | rules, each committed before its results |
| [`test_queue.json`](test_queue.json) | exact definition and expected sign of the first 18 |
| [`EVIDENCE.md`](EVIDENCE.md) | every research claim with its source and the skeptic's verdict |
| [`results/`](results/) | full output, including other horizons and the bot's 72 names |

Contains information from [defeatbeta/yahoo-finance-data](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data), made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Snapshot of 2026-12-30.

None of this is investment advice.
