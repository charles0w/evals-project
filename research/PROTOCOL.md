# Pre-registered signal test protocol

**Committed before any result was computed.** Check the git history: this file lands in a commit of its own, ahead of any results file. If a later commit edits the rules below, treat the affected results as exploratory.

## Why this exists

We are about to test 18 ideas. Test 18 useless ideas at the usual 5% level and there is a 60% chance that at least one looks like a winner. The rules are fixed now so that the best-looking backtest cannot choose its own exam.

## Data

- Prices, dividends, splits, quarterly EPS, sector labels, SEC filing timestamps: [`defeatbeta/yahoo-finance-data`](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data) (ODC-BY), snapshot of 2026-12-30.
- Announcement dates: the dataset's earnings calendar from 2023 on. Before 2023, the last 8-K filed on or before that quarter's 10-Q/10-K. Checked against the 2023+ calendar on the top 1,000 names, that rule finds the exact date 87.7% of the time and is within one day 91.4% of the time.
- SEC timestamps are UTC, except June to September 2026, which are stored as Eastern time. Both are converted to Eastern.

### Known defects, accepted up front

| Defect | Effect |
|---|---|
| Delisted stocks are missing (SIVB, TWTR, FRC, ATVI are absent) | Survivorship bias. It inflates long-only results most and long-short spreads less. Any pass needs a retest on survivorship-free data. |
| About 9-12% of pre-2023 announcement dates are wrong | Adds noise, pulls effects towards zero |
| EPS may be restated rather than as first reported | Could flatter SUE signals |
| Sector labels are today's, not historical | Small look-ahead in sector-relative tests |
| No analyst consensus | SUE is the seasonal (year-over-year) version, not the bot's analyst version |

## Universe

Top 1,000 US stocks by median daily dollar volume in the **previous** calendar year, price at least $5 at entry. The bot's 72 names are always reported separately but never decide a verdict: about 288 events a year is too few.

## Sample split

| Sample | Dates | Role |
|---|---|---|
| **PRIMARY** | announcements 2008-01-01 to 2022-12-31 | decides the verdict |
| **CONFIRM** | announcements 2023-01-01 to 2026-11-30 | must agree in sign |

Exceptions fixed now: D02 uses 2019 on and D04 uses 2022 on as its verdict sample, because the source papers' data ends there. CONFIRM is not pristine for E01, E02, E07 and N01: published 2023-26 results helped shape them.

## Entry, exit, label

- Entry is the **open of session d+2**, where d is the announcement date (rolled forward if not a trading day). This is safe whether the print came before the open or after the close.
- Exit is the close of session d+1+H.
- Label is total return (dividends included) minus beta times SPY total return over the same window. Beta uses sessions d-250 to d-30, minimum 120 observations, clipped to [0, 3]. No pre-event alpha is ever subtracted.
- Labels are winsorized at 1% and 99% within each quarter.
- Each signal has one primary horizon. Horizons 5, 10, 20 and 60 are all reported.

## Estimator

- Fama-MacBeth by calendar quarter (by month for the daily cross-section signals): one cross-sectional regression per period, then the mean coefficient across periods.
- Scores are percentile-ranked to [-0.5, +0.5] unless the spec defines a flag. The coefficient therefore reads as the top-to-bottom return difference.
- t-statistic: Newey-West with 4 lags on the period coefficients.
- A period needs at least 100 events, or at least 200 stocks for monthly tests.

## Verdict rules

| Verdict | Rule |
|---|---|
| **PASS** | pre-stated sign, abs(t) at least **2.8** in PRIMARY (one-sided 5% split across 18 tests), same sign in CONFIRM, and still positive after 10 bp round-trip stock cost on the top-minus-bottom spread |
| **WEAK** | pre-stated sign with abs(t) at least 2.0 in PRIMARY and same sign in CONFIRM |
| **FAIL** | anything else, including a significant result with the wrong sign |

One primary coefficient per signal. Everything else is descriptive and cannot rescue a FAIL.

## Pipeline checks, run before reading results

1. **Shuffled labels:** permute labels within each quarter 200 times. The t-statistics must be centered on zero with standard deviation near 1.
2. **Random dates:** move each event to a random non-earnings date for the same stock. E01 should show nothing.
3. **Planted signal:** add a known +0.50% effect. The pipeline must recover it.
4. **Independent rebuild:** a second implementation, written from the spec without seeing the first, must match the primary coefficient closely.

## Test queue

Definitions, expected signs and sources are in [`test_queue.json`](test_queue.json), frozen in the same commit.
