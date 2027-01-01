# Batch 7: the same ideas in the next 2,000 stocks

**Committed on January 1, 2027, before any return of these stocks was linked to any signal.**

Batches 1 to 6 looked only at the 1,000 US stocks with the highest dollar volume. That is where published effects are weakest, because that is where the most money looks for them. In batch 6 nothing passed there, and the five leads were weak. Two questions are left, and stocks ranked 1,001 to 3,000 can answer both, because nobody here has looked at them:

1. Do the leads show up again in other stocks? If not, they were probably luck.
2. Does the drift after earnings, which the bot trades, exist where fewer people look?

A small account can trade these stocks. A large fund mostly cannot.

## Data

- **Universe:** rank 1,001 to 3,000 by the median daily dollar volume of the year before, and at least $1 million a day in that year. At least $5 as traded, at the open on the day of the purchase. Same source, same first and last day, same exclusion of funds as `panel.py`.
- **Repairs, by rule and not by eye.** A day is blanked when the close moves more than 60% up or 40% down and is back within 10% of the old level within 5 sessions. A jump that matches a listed split within 25%, within 5 sessions of its date, is a split the price missed, and is corrected. The same share under two tickers counts once. What the rules change is logged.
- **Signal tables and earnings dates:** the scripts of batch 6 (`features/`, `signals/panel2.py`), on this universe. Corrections by hand for single stocks apply only where the stock is in this panel.
- **PRIMARY** to December 2022, from January 2008 or the first month with at least 300 stocks that have a value. **CONFIRM** January 2023 to November 2026.
- **Companies that no longer trade are missing.** That matters more here than among large stocks. It makes every average return too high. Each test compares stocks with other survivors, which removes part of the problem, not all of it.

## Eleven tests

Definitions, engine, horizons and units are those of batch 6, with the readings its referee fixed: a stock is held only while it is in the universe, every month with at least one day in the market counts for event books, and every trade is charged.

| id | What | Comes from | Expected |
|---|---|---|---|
| R1 | Average of four account ranks | B3 | + |
| R2 | Positive and specific earnings calls | B5 | + |
| R3 | Momentum divided by volatility, among all stocks of this universe | B8 | + |
| R4 | Buyback announced, 60 sessions | Part E | + |
| R5 | An executive leaves, 60 sessions | Part E | - |
| R6 | Earnings drift: SUE slope, 20 sessions | E01 | + |
| R7 | Ten event features, equal weights, 20 sessions | C1 of batch 3 | + |
| R8 | More drift on crowded reporting days | S5 | + |
| R9 | Purchases by insiders without a yearly pattern, 60 sessions | C3 | + |
| R10 | The bot's job with 14 signals, fitted each year on this universe's own past, 5 sessions | D3 | + |
| R11 | The bot's shipped model, top minus bottom fifth within each quarter, 5 sessions | audit | + |

R11 is the cleanest test the bot's model has had: it was trained on 72 large stocks, so every one of these events is new to it, in all years.

For information only: B1 (issuers), because R1 contains it; the size, momentum and volatility books; the long side of every test against SPY.

## Costs

0.15% of the value of every purchase and sale, three times the rate for large stocks. The cost at which each result falls to zero is reported too.

## Verdicts

The signs are fixed and there are eleven tests, so one in twenty is too easy again.

- **REPLICATED:** t of at least **2.8** in PRIMARY with the expected sign, the same sign in CONFIRM, above zero after costs in both, and t of at least 2 when the best calendar year is left out and when everything is bought one session later (R4 to R11) or one month later (R1 to R3).
- **LEAD:** t of at least 2.0 in PRIMARY with the expected sign, the same sign in CONFIRM, above zero after costs in both.
- **FAIL:** the rest.

By luck alone we expect about one lead in ten runs of this whole page, and a false replication in less than one in fifty.

## What follows, decided now

- **Nothing is traded with real money, whatever comes out.**
- A REPLICATED signal goes into the bot's paper test with shares, as a proposal the owner can accept or not.
- A lead of batch 6 that also leads here goes into the forward test on paper. A lead of batch 6 that has the wrong sign here is dropped from it.
- If R11 is at or below zero, the write-up says that the bot's model has no skill outside the stocks it was trained on.
- If R6, R7 and R10 all fail, we stop looking for a better stock picker after earnings in this data.

## Checks

Two people write the tests separately, from this page. A referee explains every gap and attacks whatever replicates. The panel is checked first, by someone who does not look at signals: a sample of prices against what insiders reported to have paid, and the largest moves by eye.
