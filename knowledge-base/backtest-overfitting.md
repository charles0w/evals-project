---
title: Backtest Overfitting (Test on Years It Has Never Seen)
type: concept
domain: general
summary: "A backtest is an eval, and it fails the same ways: testing on training data,
  trying many variants and reporting the best, and scoring against no baseline. Fix the
  rules before looking, test on data the model never saw, and compare with doing nothing clever."
source: ../research/PROTOCOL.md
tags:
- eval-kb
- statistics
- backtesting
- concept
---
# Backtest Overfitting (Test on Years It Has Never Seen)

**TL;DR:** The same model can look excellent and worthless depending on whether the test period overlaps its training period. Check that first.

## What it is

ai-trading-bot's shipped model, scored on the 5-day return after earnings across the top 1,000 US stocks (top-ranked minus bottom-ranked, after removing market moves):

| Period | Top minus bottom | t | |
|---|---|---|---|
| 2023 to 2026 | +0.78% | 3.9 | the years it was trained on |
| 2008 to 2022 | -0.30% | -1.6 | never seen |

The first row alone would have been a convincing slide. It is not plain memorizing: 96% of those events are companies outside the default training list, and the model did better on them than on the listed ones. It learned a tilt that paid in one period and not in the other, which is the more common and more dangerous kind of overfitting, because new companies do not expose it. Only new *years* do. Source: [`research/model_audit.py`](../research/model_audit.py).

## Why it matters / when to use

Every eval that involves choosing something (a prompt, a rubric, a model, a trading rule) can overfit the same way. Three habits catch most of it:

- **Write the rules down first.** [`research/PROTOCOL.md`](../research/PROTOCOL.md) fixed the sample split, the expected signs and the pass mark in a commit made before any result existed.
- **Raise the bar for every extra thing you try.** At the usual 5% level, 27 useless ideas give about a 75% chance of at least one false winner. We required t of 2.8 for the first 18 tests and 2.9 after that, not 2.0.
- **Compare with the lazy strategy.** The bot's live ML layer was right 53% of the time. Always saying "up" on the same stocks and days was also right 53% of the time.

## Gotchas

- **A random train/test split is not out of sample for time series.** Shuffling puts the same week on both sides. Split by date and leave a gap.
- **Repeat calls are not new evidence.** 111 calls on 44 stocks over 8 weeks is far fewer than 111 independent bets. Cluster by week.
- **Check the machinery on fake data.** Shuffled labels should score nothing and a planted effect should be found. Check the checks too: our first placebo moved each earnings surprise to a random date and "found" +0.4%. Half of those dates fell before the announcement, so the placebo itself was peeking at the future. With later dates only, it found nothing.
- Pre-registration only works if failures get published too.

## Source & related

- Primary: this repo's own tests, [`research/`](../research/)
- Related: eval-statistics · benchmark-contamination · golden-datasets
