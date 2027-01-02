# Batch 11: three dates on which large funds have to trade

**Committed on January 2, 2027, before any of these numbers was computed on our data.**

Batches 1 to 9 looked for patterns in prices and company news. This one asks about the calendar. Some large investors must buy or sell on fixed dates, whatever the price. Three rules try to be on the other side of that. All three trade only SPY and TLT, two of the most traded funds there are.

Ten ideas were proposed by three scouts. A skeptic dropped seven. The reasons are at the end.

## What is already known, and what that means

- **The sources used almost the same years as we have.** So each rule names the years its source did not use, and has to hold there too. A pass of X1 or X2 would mean "a known result, repeated on our data".
- **We read summaries and search extracts of the papers, not the full texts.** Most paper sites are blocked from here.
- **Blogs have published results of X1 and X2 on the same two funds** up to 2025 or 2026, and they are good. For X3 nobody here has seen a result for the 138 dates its authors did not use.
- On our data, only the general noise was measured, on other days than the ones these rules trade. It decided which ideas were worth testing.
- Our estimate is a chance of 15% to 22% for each to pass.

## Common rules

- **Sessions** are the days on which SPY has a price in the data. C = close, O = open, D = dividend with its ex-date on that session (0 if none). Prices are adjusted for splits and not for dividends.
- **T** is the last session of a calendar month. T-4 is four sessions earlier. The five sessions T-4 to T are the **window**.
- **Cash** on a session: the last 3-month Treasury yield dated before it, times the calendar days since the session before, divided by 365.
- **Costs:** 0.02% of each purchase or sale, as in batch 8.
- **PRIMARY** ends in December 2022. **CONFIRM** is January 2023 to November 2026.
- **t** is the plain one: average divided by (standard deviation / root of n), n-1 in the standard deviation. In a regression it is the ordinary one.
- A month without a price that is needed is left out and counted. No data is corrected by hand.

## X1. Month end: hold whichever of SPY and TLT has lagged this month

*Why:* funds that hold a fixed mix of stocks and bonds sell what rose and buy what fell, often at month end (Harvey, Mazzoleni and Melone 2025).

- **Signal**, at the close of T-5: for each fund multiply (C + D) / (close of the session before) over all sessions from the first of the month to T-5. The fund with the lower product is the laggard. An exact tie counts as a month with result 0.
- **Trade:** buy the laggard at the open of T-4, sell at the close of T. Cash otherwise.
- **Window return of a fund:** (C on T + all D with ex-date on T-3 to T) / (O on T-4) - 1. A dividend with its ex-date on T-4 does not count, because the purchase is at that day's open.
- **Judged number**, one a month: window return of the laggard, minus the plain average of the window returns of SPY and TLT, minus 0.04%.
- **Periods:** PRIMARY from August 2002 (245 months). CONFIRM (47). Years the paper did not use: April 2023 to November 2026 (44).

**PASS** needs all of these, after costs:
1. t of at least **3.0** in PRIMARY
2. above zero in CONFIRM
3. t of at least 1.0 from April 2023
4. t of at least 2.0 in PRIMARY without its best calendar year (the year with the largest sum)
5. t of at least 1.5 in PRIMARY with 3 sessions (signal at the close of T-3, buy at the open of T-2) and with 7 (signal T-7, buy at the open of T-6)
6. the direction itself matters: in PRIMARY, regress the window return of SPY minus that of TLT (no costs) on +1 when SPY lagged and -1 when it led, with an intercept. The slope has a t of at least 2.0

*For information:* every date moved 10 sessions earlier; quarter ends alone; the average return of the trade above cash; each calendar year; the result without the months in which rule T5 of batch 8 holds SPY in the window; whether adding the missing TLT dividend of November 2012 ($0.26 on November 1) changes that month's signal.

## X2. Long Treasury bonds in the last five sessions of the month

*Why:* bond indexes change at month end, and funds and insurers that follow them have to buy longer bonds (Hartley and Schwarz, "Predictable end-of-month Treasury returns").

- **Series A, the 10-year note,** worked out from yields, no costs. Its sessions are the rows with a 10-year yield. Return of day t: the price on day t of a 10-year note issued at par the session before, minus 1. With c = yield of the session before, y = yield of day t, g = calendar days between them / 365.25:
  price = sum over k = 1 to 20 of (c/2) x (1 + y/2)^(-2 x (k/2 - g)), plus (1 + y/2)^(-2 x (10 - g)).
  Window return = product of (1 + return) over the last five of these sessions in the month, minus 1, minus the cash of those five sessions.
- **Series B, TLT:** buy at the open of T-4, sell at the close of T, every month. Window return as in X1, minus 0.04%, minus the cash of sessions T-3 to T.
- **Month return** of each series: its total return from the last close of the month before to the close of T, minus the cash of all sessions of the month.
- **Judged number:** regress the window return on the month return, one pair a month. The intercept is what the last five sessions earn beyond holding the same bond all month.
  *Note on the wording, added after the run: this is what is left after taking out how the bond moved that month. It is not the five sessions minus the month.*
- **Periods:** A PRIMARY from February 1990 (395 months). B PRIMARY from August 2002 (245). CONFIRM (47). Years the paper did not use: January 2019 to November 2026 (95).

**PASS** needs all of these:
1. A: t of at least **3.0** in PRIMARY
2. B: t of at least 2.0 in PRIMARY
3. A: t of at least 1.0 from January 2019
4. B in CONFIRM: intercept above zero, and average window return above zero (it is already after costs and above cash)
5. A: t of at least 1.5 in PRIMARY with the last 3 and with the last 7 sessions
6. A: t of at least 2.0 in PRIMARY without its best calendar year (the year with the largest sum of window returns)

*For information:* the last session alone; each calendar year; without 2008, 2020 and 2022.

## X3. SPY into the morning of the monthly option expiry, and out of it that day

*Why:* index options that expire on the third Friday are settled at that morning's opening prices. Dealers who hedge them push the market up overnight, and it falls back during the day.

- **Event day F:** the Friday dated 15 to 21. A month in which the market is closed that day is left out.
- For every session: NIGHT = (O + D) / (close of the session before) - 1. DAY = C / O - 1. GAP = NIGHT - DAY. (SPY usually pays its quarterly dividend on exactly these Fridays, so D matters.)
- **Trade:** a sleeve that is normally half SPY and half cash goes all in at the close before F, out at the open of F, and back to half at the close of F.
- **Judged number**, one per event: GAP of F, minus the plain average GAP of all other sessions of the same calendar month, minus 0.08%. It is stated for a full switch. The half-and-half sleeve earns half of it.
- **Periods:** PRIMARY from February 1996 (317 events). CONFIRM (45). Years the paper did not use: 1996 to 2002 and January 2022 to November 2026, taken together (138).

**PASS** needs all of these:
1. t of at least **3.0** in PRIMARY
2. above zero in CONFIRM
3. t of at least 1.0 in the years the paper did not use
4. in PRIMARY, before costs: the night of F above the average night of its month, and the day of F below the average day of its month, on average
5. t of at least 2.0 in PRIMARY without its best calendar year (the year with the largest sum)

*For information:* March, June, September and December against the other months; the night alone and the day alone; the second Friday instead of the third; PRIMARY from 2001 on, because SPY cost more to trade before; the cost at which the result is zero.

## Verdicts

- **PASS:** every line above. **LEAD:** t of at least 2.0 for the first line in PRIMARY, and above zero in CONFIRM (for X2: series A 2.0 in PRIMARY, and series B above zero in PRIMARY and in CONFIRM). Everything else is **FAIL**.
- **Why 3.0:** with these three we are at about 103 tests. One lucky pass in 740 at a t of 3.0 would be too many for that count. The added line on unused years brings it to about one in 1,500 or better.
- **What these tests can see.** X1 finds a difference of 0.42% a month at a t of 3.0, and we expect 0.15% to 0.30%. X3 needs 0.28% per event, and the paper suggests 0.20% to 0.25%. So X1 and X3 can fail although the effect exists. A FAIL means "not shown". X2 is the strongest: it needs 0.18% a month, and the paper suggests 0.15% to 0.20%.

## What follows, decided now

- **X1 passes:** a proposal for a paper test, about $10,000 once a month for five sessions. If X2 passes as well, it is only written down next to X1, because both hold TLT whenever stocks led the month.
- **X2 passes alone:** the same proposal, with TLT every month.
- **X3 passes:** first a log without orders, because nobody knows whether a paper account gets real opening prices.
- **A LEAD** is written down for later months, and nothing else. **A FAIL** is not tried again on this data with other days, funds or lengths.
- Nothing here goes to real money.

## Checks

Two people write the program separately from this page. They compare the dates, the signals and the dividends before they compare results. With an unchanged yield, a day of the 10-year note must earn about the yield times days / 365. Then someone tries to break whatever passes.

## Ideas that were dropped

- **SPY around Federal Reserve decisions:** batch 6 already looked, and it has been about zero since 2023.
- **Municipal bond funds in January** and **funds that fell behind their group:** a good reason, and too few Januaries or too high costs.
- **Funds named in an activist's filing:** we cannot see who filed.
- **Choosing among buybacks:** a second look at the events behind our one stock signal that survived. That is how good results get invented.
- **The night before the expiry alone,** and **a four-session version of X1:** second tries at the same questions.
