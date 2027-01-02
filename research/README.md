# Signal research

Eleven batches of tests, December 2026 and January 2027. The question: is there a trading signal that would make [ai-trading-bot](https://github.com/charles0w/ai-trading-bot) better? Every batch has its rules written down and committed before its results.

## In short

**Nothing here is good enough for real money.** About 100 tests, and three survived well enough to follow on paper:

| | To 2022 | 2023-2026 | What speaks against it |
|---|---|---|---|
| **Companies that announce a share buyback**, next 60 sessions, stocks ranked 1,001 to 3,000 | +0.80% a month against similar stocks (t = 4.2) | +0.53% (t = 1.9) | About half of it goes: 2008-2012 was unusually good on few stocks, and companies that no longer trade are missing. Since 2023 a small account that bought them would most likely have trailed SPY |
| **Buying SPY after a two-day dip** in a rising market | +0.31% a month (t = 3.4) | +0.20% (t = 1.2) | Most of it was earned before the rule was published in 2008. Nine trades a year |
| **Long Treasury bonds (TLT) in the last five sessions of each month** | +0.27% a month after taking out the bond's own move that month (t = 3.0) | +0.26% (t = 1.2) | Already published, so this is a known result repeated. TLT alone since 2019 is not proof (t = 1.7). About $250 to $380 a year on $10,000 |

- **The bot's own model has no skill we could find outside the years it was trained on.** On companies it had never seen, its favorites lost to its least favorites in 2008-2022 (t = -1.7) and won in 2023-2026 (t = 2.4), which is when it was trained.
- **The bot's core idea does not pay for its costs.** In large companies we could not find it. In smaller ones there is a hint until 2022 (t = 2.1). Since 2023 it cannot be told from zero, and in smaller companies costs are larger than what is left.
- **We have stopped looking for a better stock picker after earnings in this data.** That was decided before batch 7, in case its three tests of the idea failed. They did.

| Batch | Question | Answer |
|---|---|---|
| 1-3 | 27 signals, most of them around earnings, in the 1,000 most traded stocks | none passed |
| [4](#batch-4-should-the-bot-sell-differently), 5 | Should the bot sell its options differently? | no, also not on [real option prices](#batch-5-the-same-question-on-real-option-prices) |
| [6](#batch-6-new-data-the-right-dates-one-combined-model) | New data, the right earnings dates, one combined model | none passed, five weak leads |
| [7](#batch-7-the-same-ideas-in-the-next-2000-stocks) | The same ideas in the next 2,000 stocks | **buybacks hold**, the leads do not |
| [8](#batch-8-when-to-hold-the-market-instead-of-which-stock) | Six popular rules for when to hold the market | **one passed**, the two-day dip |
| [9](#batch-9-do-dips-bounce-in-single-stocks-too) | Do dips bounce in single stocks too? | until 2022, and too little to pay for trading |
| [10](#batch-10-should-the-bot-buy-only-cheap-options) | Should the bot buy only cheap options, and not before the monthly expiry? | no answer (too little trading in these options), and no |
| [11](#batch-11-three-dates-on-which-large-funds-have-to-trade) | Three dates on which large funds have to trade | **one passed**, bonds at month end |

## Batches 1 to 3

We wrote down how we would judge them, and then tested 27 signals. **None passed.** One reached "weak", and it does not survive a stricter t-statistic.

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

**Correction.** The rules page says there is no free option history. There is: [Alpaca](https://docs.alpaca.markets/docs/historical-option-data), the bot's own broker, has it from February 2024. I found that after the results were in, so it became the next test, batch 5.

**What to expect from the paper account.** On modelled prices, today's trade wins about 38% of the time and loses 2% to 5% of the money paid, on average. (Batch 5: on real prices from 2024 on it roughly breaks even.) The model's picks did slightly worse than buying the same option on every company that reported, in all seven trade shapes and both periods. None of those gaps is clear of luck (t between -1.8 and -0.3).

**How many paper trades would prove the model works?** More than we will ever have. The counts run from 15,000 to 360,000 trades, and the bot's 72 names give about 165 a year. They also swing widely with small changes in definition, so do not rank the shapes by them. The paper account shows that the machinery works. It cannot show that the model does.

**Run again on the right earnings dates** (see batch 6: a quarter of the dates before 2023 were wrong): the same answer. Selling after 5 sessions gets t 1.4 in 2008-2022, and nothing else gets above zero. [Numbers](results/batch4_right_dates.json).

Two people built this without seeing each other's numbers. Model score, entry price, expiry and volatility matched on all 37,083 trades they both had. Two small differences in reading the rules explain every gap between them.

## Batch 5: the same question on real option prices

Batch 4 used modelled option prices, and its referee suspected that the prices made the result. Alpaca has real ones since February 2024. [Rules](PROTOCOL-batch5.md), fixed before one real price was seen. The program is a job in the bot's repo, and it ran once, on January 2, 2027. [Totals](results/batch5.json).

**Answer: leave the bot's exit alone.** On 4,383 of the model's calls, selling after 5 sessions earned 0.02% of the stock price per trade more than today's rule (t = 0.6). It needed t = 3.1.

| The same trades | Sell after 5 sessions minus today's rule | t |
|---|---|---|
| on batch 4's modelled prices | +0.16% | 2.9 |
| **on real prices** | **+0.02%** | **0.6** |

**So the lead came from the model and not from the market.** The modelled prices were right on average (the real price was 1.00 times the modelled one in the middle case), and off by more than a fifth in about half of the trades. Right on average was not enough: the errors helped one exit. That is worth remembering for every backtest of options that has no real prices in it.

**What today's trade earns.** About nothing: +0.7% of the money paid per trade, after an assumed spread of 4.5%. Give or take 6%, so it may as well be a loss. On the bot's own 72 stocks it is +1.1%, give or take 8%. That is better than the loss of 2% to 5% that batch 4 expected. But these are the years the model was trained on, so new years will more likely be worse than better.

Three limits. Real quotes were not available, so the spread is assumed. 720 trades (14%) had no option near the stock price that traded that day, nearly all in smaller stocks. And as agreed beforehand, this exit will not be tested on this data again.

## Batch 6: new data, the right dates, one combined model

Three things were new: every insider trade, company filing and earnings call since about 2005 with the time it became public; the right earnings dates; and a model that uses all signals at once. Fifteen new tests and 22 reruns in the 1,000 most traded US stocks. [Rules](PROTOCOL-batch6.md), fixed first. [Numbers](results/batch6.json). [What two attackers found](results/batch6_attacks.json).

**Nothing passed.** A pass needed t = 3.3 before 2023, the same sign after, and a profit after costs. Five reached "lead" (t = 2.0), which means worth watching and nothing more:

| Lead | To 2022, % a month | t | 2023-2026 | t | What the attackers found |
|---|---|---|---|---|---|
| B3: four account figures together | +0.54 | 2.6 | +0.52 | 0.9 | Holds, but most of it was earned in 2021-22 |
| B5: positive, specific earnings calls | +0.27 | 2.6 | +0.28 | 1.1 | Holds in the smaller stocks only, where trading costs more (t = 1.6 at 0.10% a trade) |
| B1: companies that issue shares do worse | -0.47 | -2.3 | -0.50 | -0.8 | All of it comes from 2021-22. Contained in B3 |
| B8: momentum divided by risk | +0.73 | 2.2 | +0.91 | 1.0 | Is ordinary momentum. Lost 45% in its worst year |
| S5: more drift on crowded reporting days | +1.17* | 2.0 | +0.67* | 0.5 | Falls below 2 when either of two data faults is repaired |

\* Slope, not a return. In money, the top fifth beats the bottom fifth by 0.3% a trade before costs.

- **Buying only the good side did not beat SPY** for any of the four books: between 0.00% and 0.04% a month after costs up to 2022, and less than SPY after that for three of them. The gains need short positions in about 150 stocks.
- **The combined models found nothing new.** A ridge model and boosted trees on 36 signals have t = 1.7 and 1.4. After taking out size, momentum and volatility, both are zero.
- **Retraining the bot's model did not fix it.** With 14 signals and a fresh fit every January it worked until 2022 (t = 2.6) and then pointed the wrong way (-1.1).
- **The bot's own model looks worse on the right dates.** In 2008-2022, its favorites lost to its least favorites with a plain t of -2.4 (it was -1.4 on the old dates).
- **The wrong dates hid things. They did not invent a winner.** The surprise signal E01 is still missing (plain t 1.0 before, 1.1 now). Fading past winners (S2) grew from -2.6 to -3.3 but still flips after 2022.
- **The nearest miss is buybacks.** Stocks that announce one beat the average by 0.36% a month for 60 sessions (t = 3.2, then 1.2). It was listed as information only, so it cannot pass here. Batch 7 tests it on other stocks.
- **How much of this is luck?** With 57 results, the best one reaches t = 3.3 by luck alone in 4% to 9% of runs. Luck gives about two results above 2, and we have 14, many of them the same few known effects. But since 2023 those 14 average a t of only 0.25, and luck does as well about one time in five.

Two teams built every new test without seeing each other's numbers, and a referee found the line of code behind every gap. One verdict changed (C1, late reporters, from lead to fail).

## Batch 7: the same ideas in the next 2,000 stocks

Batches 1 to 6 looked only at the 1,000 most traded stocks, where the most money looks for signals. This one takes eleven ideas to the stocks ranked 1,001 to 3,000, which nobody here had looked at. After the rules for price and volume that is about 400 tradable stocks a day in 2008 and 1,700 today. Real signals should show up again. Luck should not. [Rules](PROTOCOL-batch7.md), fixed first. [Numbers](results/batch7.json).

| | What | To 2022 | t | 2023-2026 | t | |
|---|---|---|---|---|---|---|
| **R4** | **Buyback announced, held 60 sessions** | **+0.80% a month** | **4.2** | **+0.53%** | **1.9** | **REPLICATED** |
| R1 | Four account figures together (lead B3) | +0.35% a month | 1.6 | +0.54% | 1.0 | FAIL |
| R2 | Positive, specific earnings calls (lead B5) | +0.19% a month | 1.4 | 0.00% | 0.0 | FAIL |
| R3 | Momentum divided by risk (lead B8) | +0.26% a month | 0.9 | +0.75% | 1.3 | FAIL |
| R5 | An executive leaves | -0.30% a month | -1.6 | -0.75% | -3.0 | FAIL |
| R6 | Drift after an earnings surprise | +0.79% a trade* | 2.1 | +0.34% | 0.7 | FAIL, costs |
| R7 | Ten event signals together | +0.57% a trade* | 1.3 | +0.69% | 0.8 | FAIL |
| R8 | More drift on crowded days (lead S5) | +0.56* | 0.6 | +0.50 | 0.5 | FAIL |
| R9 | Unusual insider purchases | +0.27% a month | 1.3 | -0.10% | -0.2 | FAIL |
| R10 | The bot's job with 14 signals, refitted every year | +0.44% a trade | 3.0 | -0.03% | -0.1 | FAIL, sign and costs |
| R11 | The bot's own model | -0.27% a trade | -1.7 | +0.80% | 2.4 | FAIL |

\* Slope over the rank. In money it is less: for R6 the top fifth beats the bottom fifth by 0.69% a trade before costs.

**The leads of batch 6 did not come back.** They keep the right sign and none reaches t = 2. That looks more like luck than like something real.

**Buybacks did, and then we tried to break them.** [What the attacker found](results/batch7_attack.json), [the referee's checks](results/batch7_checks.json):

- **It is not an error, and luck is an unlikely reason.** Code written from scratch gives the same result (t = 4.1). 26 of 28 filings read by hand are what they should be. No year, no sector and no ten stocks carry it. In 160 rounds with shuffled news the highest t was 3.0. By estimate, the best of all our tests reaches 4.2 about once in 500. It also shows in the 1,000 largest stocks (+0.36%, t = 3.2, then +0.33%, t = 1.2). A third of the companies here also appear there, in other years. Without them t is 3.6, then 1.2.
- **It may be the companies and not the news.** The same stocks bought half a year after the announcement still earned +0.52% a month (t = 2.8).
- **It is smaller than it looks.** All ten best months lie in 2008-2012, with 6 to 24 stocks held. 2013-2022 alone gives +0.56%. And about a third of such announcements came from companies that no longer trade, and those did worse. With them back in, 2013-2022 gives +0.35% to +0.46% a month instead of +0.55%. After costs, 0.13% to 0.23% is left.
- **It is weak since 2023.** With another way to read the filings, t falls from 1.9 to 0.4 for those years.
- **You have to be quick.** A good part of the gain comes on the first day. Bought a week later, nothing is left after costs since 2023.
- **It did not beat SPY lately.** A simulated account with 20 such stocks earned 15.0% a year since 2023. SPY earned 19.6%, and was ahead in 91% of the runs.

Plan with about 0.4% a month before costs, against similar stocks and not against SPY. That is enough for a test on paper and not for money.

**What we decided beforehand and now applies:** buybacks become a paper test in the bot, if its owner wants that. The search for a better stock picker after earnings stops here. And the bot's model is described as it is: no skill outside the years it was trained on. (The rule said "outside the stocks it was trained on". The result points at the years instead: it did fine on stocks it had never seen while those were its training years, and failed in the years before.)

Two people wrote the tests separately and agree on every verdict. A referee explained every gap. The stocks in this batch cost more to trade, so every purchase and sale is charged 0.15%.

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

**T5 passes, and it is smaller than it looks.** It was published in 2008, tuned on the years before. In 1996-2008 a trade earned 0.65% more than the same number of ordinary days. Since 2009 it earns 0.24% more (152 trades, t = 1.8), and for 2009-2022 alone the monthly figure has a t of only 1.2.

In its favor: it is above zero in every period and on all five US stock funds (they move together, so that is not five proofs), it works when bought a few hours later, and random days do as well only 1% of the time. [Checks](results/batch8_checks.json), chosen after the result.

It trades about nine times a year and is in the market 11% of the time. So it cannot replace SPY, which earned more. It may be a small extra, and it is cheap enough to try on paper. But proof is far away: with the gain it has had since 2009, it takes about 180 trades, some 20 years, for an even chance to stand out from luck. (I first wrote 55 trades and six years, also in the rules of batch 9. That was wrong: it counted the whole gain of a trade, not the part above a normal stretch.)

T1 did what its fans say: the worst fall was 24%, against 55% for SPY and 45% for holding as much SPY as the rule did on average. It did not earn more for it.

Two people computed all six separately. Every number agrees.

## Batch 9: do dips bounce in single stocks too?

If T5 works for a general reason, it should show in single stocks, and there it would trade thousands of times a year. So we ran the same rule on every stock. [Rules](PROTOCOL-batch9.md), fixed first. [Numbers](results/batch9.json). In % a month against the average stock:

| | What | To 2022, before costs | t | After costs | t | 2023-2026, after costs | |
|---|---|---|---|---|---|---|---|
| V1 | Every dip, 1,000 most traded stocks | +0.46 | 2.5 | -0.33 | -1.8 | -0.46 | FAIL |
| V2 | Only dips without a company filing | +0.50 | 2.7 | -0.29 | -1.6 | -0.49 | FAIL |
| V3 | Weekly losers against winners of the same sector | +0.92 | 3.8 | +0.25 | 1.0 | +0.09 | FAIL |
| V4 | V2 in the next 2,000 stocks | +0.20 | 1.0 | -2.06 | -10.6 | -1.74 | FAIL |

**There is a bounce until 2022, and it is too small to trade.** V1 and V2 pay about 0.03% per purchase or sale, and trading a stock costs 0.05% or more. Since 2023 the bounce is not clear even before costs (t = 0.6). An account with ten such stocks trailed SPY in 98% of the draws since 2023, and before that in 88% (every dip) or 61% (quiet dips). And stocks that fell and never came back are missing from the data, which makes all of this look better than it was.

One thing fits the explanation that people who must sell fast push the price too low: until 2022, dips that follow company news did not bounce (-0.23, t = -1.2), while quiet ones did. Since 2023 that difference is gone (+0.26 against +0.27). So this supports T5 only a little.

Two people computed it separately. All verdicts agree, and no result differs by more than 0.07.

## Batch 10: should the bot buy only cheap options?

An option is cheap here when the market expects less movement than the stock has really shown over the past year. The bot pays the spread anyway, so picking the cheaper options would cost nothing extra. We bought a call and a put of each stock on real prices since February 2024 and hedged the stock's moves, so only the price of the option counts. [Rules](PROTOCOL-batch10.md), fixed before one price was seen. Three more were added while building, also before any price was seen: two make a yes harder, and one lets a question be asked again if there was too little data. It ran once, on January 2, 2027. [Totals](results/batch10.json).

| | Question | Result | t | Needed | |
|---|---|---|---|---|---|
| W1 | Do cheap options earn more than dear ones? | -0.17% of their price a week | -0.2 | 3.0, in 50 weeks or more | **no answer**, only 41 weeks |
| W2 | Do options lose more over the weekend of the monthly expiry? | -1.73% of their price | -1.8 | -2.8 | **FAIL** |

**Nothing changes in the bot.**

- **W1 stays open, and it does not look promising.** Only 27% of the 22,702 pairs could be used. 65% had fewer than 10 trades in one of the two options on a day we need, and 7% had an ex-dividend day. Within the bot's own 72 stocks, where trading is busier and 101 weeks count, the cheaper half earned 0.04% a week more than the dearer half, give or take 1%. That line was one condition of the test and not the test. W1 may be asked again with the same rules when 50 weeks count, in the second half of 2027. Even then it would only notice a difference of about 2.6% a week.
- **W2 leans the expected way and is too weak to use.** It was below zero in 13 of 21 months. It will not be asked of this data again.
- **Owning options probably cost money in these years.** All pairs together lost 2.3% of their price a week (t = -2.3), before any spread, and pairs on SPY lost 1.9% (t = -1.9). Part of the first number is an error we knew about: pairs that stop trading after a big move are left out, and those are often winners. With a model price for them the loss is 1.9% (t = -3.5). This was reported for information and was not a test. It fits what others find: on average, option buyers pay for insurance.

Two people wrote the program separately and agreed on every observation of W1 in fake markets. Two more tried to fool it.

## Batch 11: three dates on which large funds have to trade

Some large investors must buy or sell on fixed dates, whatever the price. Three rules try to be on the other side. Three scouts proposed ten ideas, and a skeptic kept these. [Rules](PROTOCOL-batch11.md), fixed before any of these results was computed. [Numbers](results/batch11.json). In % a month (X3: per expiry):

| | Rule | To 2022 | t | 2023-2026 | t | Years its source did not use | t | |
|---|---|---|---|---|---|---|---|---|
| X1 | Month end: hold whichever of SPY and TLT has lagged | +0.25 | 2.7 | +0.01 | 0.1 | -0.05 | -0.4 | LEAD, barely |
| **X2** | **Long Treasury bonds in the last five sessions of the month** | **+0.19** | **4.6** | **+0.20** | **1.7** | **+0.26** | **3.3** | **PASS** |
| X3 | SPY into the morning of the monthly option expiry, out that day | +0.17 | 2.4 | -0.05 | -0.3 | -0.03 | -0.3 | FAIL |

The X2 row is a 10-year Treasury note worked out from yields since 1990. The fund one can buy, TLT, had to hold as well: +0.27 to 2022 (t = 3.0) and +0.26 since (t = 1.2), after costs. All X2 numbers are what the last five sessions earn after taking out how the bond moved that month. They are not a lead over holding the bond all month: to 2022, TLT earned 0.31% above cash in the five sessions and 0.33% in the whole month. So the five days earned about as much as the month.

**X2 is the cleanest pass so far.** Bond indexes change at month end, and funds that follow them have to buy longer bonds. It held in the years after the paper's data. It works in years of rising and of falling yields, and to 2022 it does not hang on one year, one dividend or a few months. Of 10,000 sets of random dates, none did as well for the note and 7 did for TLT.

**What speaks against it:**

- **It is not our discovery.** The pattern was published, and blogs have run it on TLT. This is a known result, repeated on our data.
- **The fund is less sure than the note.** TLT alone since 2019 has a t of 1.7. Without its four best months, its result for 2023-2026 is about zero.
- **To 2022 it needed the closing price of the last session.** Sold at that day's open instead, TLT would have missed its mark (t = 1.8). Since 2023 the last session has lost money on average (-0.14%, t = -1.6). Afterwards TLT tends to fall.
- **It is small.** About $250 to $380 a year on $10,000 that is in use five days a month, after costs and above Treasury bills. The worst month lost 5.1%. Paper trading would need about 8 to 18 years for an even chance of t = 2, which is only a hint, and 17 to 41 years for t = 3. So a paper test can only check fills and costs.

**X1** worked until 2022 and has been about zero since. Without its best single month, 2023-2026 is below zero. It is written down for later and not followed. **X3** works in the years its authors used (t = 3.1) and not in the others.

Two people wrote the programs separately and agree on every month. The checks after the result were chosen afterwards and are marked so in the numbers.

## What to do with the bot

1. **Do not fund it.** On this evidence it fails the go-live gate in its own plan.
2. **Keep it running on paper** as an honest record. It is not a reason to expect a profit.
3. **Follow the three survivors on paper.** They are proposals in the bot's repo that change nothing until they are merged: a log of new buyback announcements (about nine in ten of them) with a comparison group, and two rules with about $10,000 a trade: SPY dips and bonds at month end.
4. **Do not retrain the bot's model on more signals.** Batches 6 and 7 tried that with 14 signals. Before costs it worked until 2022, and not after. In smaller stocks costs were larger than the gain even then.
5. **Leave the exit and the choice of options as they are.** Real option prices settled the first question (batch 5). On the second they showed nothing to act on (batch 10).
6. **If you want to do better than SPY with a small account, this data says: hold SPY.** Almost everything here that beat similar stocks since 2023 still earned less than SPY.

### Worth watching, not trading

| Lead | Why it is still interesting | Why it is not a signal |
|---|---|---|
| Four account figures together (B3) | Right sign in both universes and both periods | t = 2.6 and 1.6, mostly from 2021-22. About 95 more months for an even chance of t = 2 |
| Positive, specific earnings calls (B5) | Steady by year in the top 1,000 | Zero in the next 2,000 since 2023. About 170 months |
| Momentum divided by risk (B8) | Right sign everywhere | It is ordinary momentum, with its crashes. About 195 months |
| An executive leaves (R5) | t = -3.0 and -2.2 since 2023, in two universes | t = -1.6 and -1.9 before that, and it needs short selling |

[`forward.py`](forward.py) scores the first three on months after December 2026, with the definitions as they are today. The inputs carry the time they became public, so this can be run at any time later.

## How far to trust this

- **"We did not find drift" is not "there is no drift".** The data leaves out delisted companies. That flatters buy-and-hold results, but it can *hide* a best-minus-worst effect, because the worst companies are the ones missing. A reviewer added four failed low-surprise stocks per quarter to the main test, and it rose from +0.3% to between +0.7% and +0.9%. This should be rerun on data that includes delisted companies before anyone calls the idea dead.
- **Many dates before 2023 were wrong in batches 1 to 4.** They were inferred from SEC filings. I first wrote that 9% are off by more than a day. The exact filing times say 24%, mostly a week late. Batch 6 runs the earnings-event tests and the model audit again on the right dates. Six of the 27 signals (D01 to D04, M01, O01) were not run again. The table above shows the old numbers.
- **The surprise measure is year over year**, not against analyst forecasts. About 18% of the newest quarter's earnings are recorded as exactly 0.00, which looks like a placeholder. Dropping them does not change E01.
- **In batches 1 to 3, every test except the O01 pilot was rebuilt blind** by a second agent. (Later batches: every new test was computed twice, and most of batch 6's reruns of old tests once.) That led to about 20 corrections, listed in the results files. First-run numbers are kept there for E01 to E08 and N01 to N04. A final reviewer then rebuilt E01 and the model audit from scratch and matched them exactly. Two changed a verdict: a price filter that peeked at future splits (E03, FAIL to WEAK) and a sign error that briefly made the composite look like a lead (C1, WEAK to FAIL).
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
| [`PROTOCOL.md`](PROTOCOL.md), batches [2](PROTOCOL-batch2.md), [3](PROTOCOL-batch3.md), [4](PROTOCOL-batch4.md), [5](PROTOCOL-batch5.md), [6](PROTOCOL-batch6.md), [7](PROTOCOL-batch7.md), [8](PROTOCOL-batch8.md), [9](PROTOCOL-batch9.md), [10](PROTOCOL-batch10.md), [11](PROTOCOL-batch11.md) | rules, each committed before its results |
| `batch6_*.py`, `batch7.py`, `batch8.py`, `batch9.py`, `batch10_weeks.py`, `batch11.py` | one script per batch. How to run it is at its top. They need the tables from [`features/`](features/) |
| [`test_queue.json`](test_queue.json) | exact definition and expected sign of the first 18 |
| [`EVIDENCE.md`](EVIDENCE.md) | every research claim with its source and the skeptic's verdict |
| [`results/`](results/) | full output, including other horizons and the bot's 72 names |

Contains information from [defeatbeta/yahoo-finance-data](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data), made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Snapshot of 2026-12-30.

None of this is investment advice.
