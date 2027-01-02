# Overnight log, January 1, 2027

Everything from the night, in one place. You asked for two things at 4:09 am, and both are done: **PR #3 is merged and the account check is green** (8 of 8). Everything after that waits in draft pull requests. No order was sent and nothing was deleted.

## The short version

**I did not make the bot 10 times better. On this evidence, its idea is too small for that.** About 100 tests so far, over 20 years of data:

- **The bot's model has no skill outside the years it was trained on.** On about 2,000 smaller companies it had never seen, its favorites did worse than its least favorites from 2008 to 2022.
- **The idea behind it, drift after earnings, is small at best.** I could not find it in large companies. In smaller ones there is a hint until 2022, and not enough to pay for trading. I have stopped searching there. That was decided before the last test.
- **Two other ideas survived.** Both are small, and neither is worth money yet:
  - **Companies that announce a share buyback** do better than similar stocks for three months. It held in the next 2,000 stocks, which I had not looked at before. But it is about half as big as it first looks, and since 2023 a small account buying them would most likely have trailed SPY.
  - **Buying SPY after a two-day dip** in a rising market. It did well in old data, and much less well since it was published in 2008. Nine trades a year.
- **If the question is how to beat SPY with a small account, this data says: hold SPY.**

Details and numbers: [`research/README.md`](research/README.md), "In short".

## Needs you

1. **Your 100 shares of COP.** The paper account holds them, and the bot did not write them down. Most likely a call option from August filled after all and turned into shares. The bot never sells them and does not trade COP while they are there. Sell them in Alpaca's dashboard, or leave them.
2. **Fix the dashboard secret.** `CEOS_REPORT_SECRET` in the bot's repo must match `REPORT_SECRET` on the dashboard. Every daily run has been red since August 14 because of it, so a real problem looks like a normal day.
3. **On your Mac:** `git pull` in the bot's folder.
4. **Merge what you like.** In this order if you want all of them, any order works:

| Pull request | What it does | My advice |
|---|---|---|
| [evals-project #4](https://github.com/charles0w/evals-project/pull/4) | all the research of the night | merge |
| [ai-trading-bot #4](https://github.com/charles0w/ai-trading-bot/pull/4) | tests the 5-day exit on **real** option prices. You start it once by hand, it only reads, 20 to 40 minutes | merge and run it. It is the one open question that can be settled now |
| [ai-trading-bot #6](https://github.com/charles0w/ai-trading-bot/pull/6) | the SPY dip rule, on paper, about $10,000 a trade | merge if you want to see a second strategy run. It will not prove anything for years |
| [ai-trading-bot #7](https://github.com/charles0w/ai-trading-bot/pull/7) | writes down new buyback announcements (about nine in ten) and measures them after 60 sessions. No orders | merge if you like the idea of a proper forward test. It will most likely end with "not proven" in 2031, and it does not make the bot better |
| [ai-trading-bot #5](https://github.com/charles0w/ai-trading-bot/pull/5) | saves analysts' forecasts every day for later tests | only useful if you make the repo private first. Otherwise it does nothing |

Not urgent: label the 40 rationales in `harness/label_sheet.html`, and edit `writeups/what-broke.md`.

## What the night produced

| | Question | Answer |
|---|---|---|
| Batch 4, 5 | Should the bot sell its options differently? | No. Real option prices said the same on January 2 ([batch 5](research/README.md#batch-5-the-same-question-on-real-option-prices)) |
| Batch 6 | Insider trades, company filings, earnings calls, accounts, and a model with everything in it | Nothing passed. Five weak leads |
| Batch 7 | The same ideas in the next 2,000 stocks | Buybacks hold. The five leads do not come back |
| Batch 8 | Six popular rules: trend, momentum, risk parity, dips, overnight | One passed: the two-day dip |
| Batch 9 | Do dips bounce in single stocks? | Until 2022, and too little to pay for trading |

Every batch had its rules committed before its results. Every new test was computed twice by people who did not see each other's numbers, and what looked good was attacked before I wrote it down. Most of the old tests that ran again in batch 6 ran once. Batch 5 ran on January 2, after you merged PR #4.

**I also had to correct myself.** A quarter of the earnings dates I used before 2023 were wrong, mostly a week late (I had said 9%). The earnings tests, the check of the bot's model and the exit study ran again on the right dates. Six of the 27 first signals did not. The wrong dates had hidden some effects and invented no winner.

**From earlier in the night:** last season's calls were 1.12% behind the same bet on SPY, over 33 reports, give or take at least 1.46%. On modelled prices the paper account should lose 2% to 5% of the money paid per trade. On real option prices since 2024 the same trades roughly broke even. Either way it tests the machinery. It cannot prove the model.

## Changed in ai-trading-bot (PR #3, merged at 4:09 am when you asked)

| Problem | What it did | Now |
|---|---|---|
| Finnhub's call limit | 40 lookups dropped on nine busy days, without a word | waits until the limit resets |
| Late runs got the wrong date | calls were made before the market had reacted | dated by the last market session |
| Grading or the scan failed | that day's predictions and option prices were lost | the rest carries on and is saved |
| Full earnings calendar | the oldest days were cut off | asks again for the missing days |
| Alpaca never answers | the pass hung until GitHub stopped it | gives up after 30 seconds and recovers next hour |
| A damaged line in the predictions file | stopped all selling | stops only the buying |
| A stock skipped, no prices saved, or no daily run at all | nothing said so | a red run that names it |
| Loose package versions | a bad release could break a run overnight | fixed versions, and tests on every pull request |

The weekly report now compares every result with SPY, counts each earnings report once, and names strong calls that were not bought.

## Limits worth knowing

- **The hourly trading job has not started by itself yet** (9 am Pacific). It went live at 12:31 am. GitHub starts this repo's daily job hours late, lately six to seven and once 22, so it may still come. The market is closed until Monday, January 4. I check again tonight.
- Old data leaves out companies that no longer trade. That makes most results look better than they were. For buybacks I put the missing ones back where I could.
- The dip rule and the buyback log have never talked to the real Alpaca. Their first run after a merge is the first real test. Both say so in their pull request.
- GitHub starts the daily job hours late. When it starts before the next market open, that day's option prices are lost and the run is red. That is true and needs nothing from you.
- A stock split renames an option. The bot goes red, and you close that one by hand.
- Setting `ATB_EXECUTE` to anything but 1 also stops **selling**. To stop new trades only, commit an empty `data/paused.flag`.
- One old row in the predictions file is wrong: MSFT on July 30 shows +27%, priced before the market reacted to its earnings. I left it in. The comparison with SPY skips it.
- 16 rows from before the current bot have the sign of their return flipped. They affect only the "legacy" line of the report.

## Deletion candidates

| What | Why it could go | Risk |
|---|---|---|
| ai-trading-bot branches `claude/fix-silent-outage`, `claude/ml-paper-trades`, `claude/season-ready` | merged | None |
| ai-trading-bot branch `fix/reporter-and-miss-detection` | from August. It has no file, prediction or price that `main` lacks | None |
| ai-trading-bot `scripts/run_once.py --execute` and the old executor behind it | buys that nothing will ever sell. `paper_trade.py` replaced it | Low. Some tests use it |
| `OVERNIGHT-2026-12-31.md` and this file | one-time logs | None |

**Do not delete** the bot's `master` branch yet. It holds 11 files that `main` lacks: early versions of six scripts now in `toolkit/`, two settings files, and three documents (`docs/backtest.md`, `docs/eval-reporting.md`, `docs/prediction-loop.md`).

The list in [`OVERNIGHT-2026-12-31.md`](OVERNIGHT-2026-12-31.md) still stands.
