# Batch 3: do the weak signals add up?

**Committed before any batch 3 result was computed, but after batches 1 and 2 were read** (0 of 24 passed). That matters, so each test below is built to leave no room for choosing: every signal goes in, with the sign it was given before testing. None is dropped for having failed.

Same data, universe, samples, entry, label and estimator as [`PROTOCOL.md`](PROTOCOL.md). 27 tests in total, so PASS needs abs(t) of at least **2.9** (one-sided 5% / 27 = 2.90).

| id | What | Primary coefficient |
|---|---|---|
| C1_COMPOSITE | Equal-weight average of the prior-91-day ranks of all ten event features below, each multiplied by its pre-stated sign. Missing ranks count as 0. | rank of the average on y20 |
| C2_RIDGE | Ridge regression of the within-quarter rank of y20 on the same ten ranks plus the bot's five current features. Expanding window, refit every January, first test year 2010, training events must have exited at least 5 sessions before the test year starts. Penalty chosen from {10, 100, 1000, 10000} on the last two training years. | rank of the prediction on y20 |
| C3_TREES | Gradient-boosted trees on the same inputs and the same walk-forward. Fixed settings, no tuning: 200 trees, depth 3, learning rate 0.03, at least 500 events per leaf, L2 = 10. | rank of the prediction on y20 |

PRIMARY for C2 and C3 is 2010-01-01 to 2022-12-31, because they need training history first.

## The ten event features and their pre-stated signs

| Feature | Sign | From |
|---|---|---|
| SUE | + | E01 |
| announcement reaction (EAR) | + | E02 |
| MAX5 lottery score before the print | - | E03 |
| SUE within sector | + | E07 |
| announcement volume | + | E08 |
| gap direction x (held + volume + momentum flags - 1.5) | + | N01 |
| sum of the previous three scaled reactions | + | N04 |
| past-year run-up to d-6 | - | S2 |
| nearness to the 52-week high | + | S3 |
| previous quarter's reaction | - | S4 |

N04 and S4 carry opposite signs on overlapping information. Both stay in, because removing one now would be a choice made after seeing results.

If C2 or C3 passes, it still has to beat the bot's shipped model on the same events before it is worth deploying. If all three fail, the honest reading is that public price and earnings data does not predict post-earnings returns in large caps well enough to trade.
