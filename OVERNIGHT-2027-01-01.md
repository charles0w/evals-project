# Overnight log, January 1, 2027

What changed, what needs you, and what I would delete but did not. **After you went to sleep nothing was merged, no order was sent and nothing was deleted.** Everything waits in draft pull requests.

## Needs you

1. **Merge [ai-trading-bot PR #3](https://github.com/charles0w/ai-trading-bot/pull/3) before January 12**, when earnings season starts. It stops the bot from losing stocks. Then run the account check once: Actions → paper-trade → Run workflow, box ticked.
2. **Fix the dashboard secret.** `CEOS_REPORT_SECRET` in the bot's repo must match `REPORT_SECRET` on the dashboard. Every daily run has been red since August 14 because of it, so a real problem looks like a normal day.
3. **Look at the one position in the paper account** that the bot did not write down. After PR #3 the account check names it. The bot will never sell it, and will not trade that stock while it is there.
4. **On your Mac:** `git pull` in the bot's folder.
5. **When you like:** merge [evals-project PR #4](https://github.com/charles0w/evals-project/pull/4), a write-up, and [ai-trading-bot PR #4](https://github.com/charles0w/ai-trading-bot/pull/4), a job you start once by hand that tests the 5-day exit on **real** option prices. It only reads, and takes about 20 minutes.

Still open from last time, not urgent: label the 40 rationales in `harness/label_sheet.html`, and edit `writeups/what-broke.md`.

## What I learned

**The model does not beat the market so far.** Counted once per earnings report, its calls last season were 1.12% behind the same bet on SPY, over 33 reports, give or take at least 1.46%. Luck alone could explain that, but there is no sign of an edge. An earlier number looked good (+0.65% per call) only because the whole market went up.

**A different way of selling does not help.** Tested on 37,000 past calls with modelled option prices, no other exit passed. Selling after 5 days came closest, and most of its lead came from the model of the prices. That is why there is now a job to test it on real ones. Details in [`research/README.md`](research/README.md).

**Expect the paper account to lose a little.** On modelled prices, about 38 of 100 trades win, and the average trade loses 2% to 5% of the money paid. The paper account tests the machinery, and it would take many years of trades to say anything about the model.

**Last season was lost to the dead AI key.** The model would have made about 38 strong calls from October to December, and logged none. PR #1 fixed that, but no daily run has happened since, so it is not yet proven live.

## Changed in ai-trading-bot (draft PR #3)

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

- **The hourly trading job had not started by itself yet** when I wrote this at 11:00 UTC, two and a half hours after it went live. It is switched on, and GitHub has been starting this repo's jobs about six hours late, so this may be normal. The market is closed until Monday, January 4. I check again tonight.
- None of this has talked to the real Alpaca, Finnhub or Yahoo yet. The first real test is the first run after the merge.
- GitHub starts the daily job hours late. When it starts before the next market open, that day's option prices are lost and the run is red. Six of 62 runs in the rehearsal. That is true and needs nothing from you.
- A stock split renames an option. The bot goes red, and you close that one by hand.
- Setting `ATB_EXECUTE` to anything but 1 also stops **selling**. To stop new trades only, commit an empty `data/paused.flag`.
- One old row in the predictions file is wrong: MSFT on July 30 shows +27%, priced before the market reacted to its earnings. I left it in. The comparison with SPY skips it.
- 14 rows from before the current bot have the sign of their return flipped. They affect only the "legacy" line of the report.

## Deletion candidates

| What | Why it could go | Risk |
|---|---|---|
| ai-trading-bot branches `claude/fix-silent-outage`, `claude/ml-paper-trades` | merged | None |
| ai-trading-bot branch `fix/reporter-and-miss-detection` | from August. It has no file, prediction or price that `main` lacks | None |
| ai-trading-bot `scripts/run_once.py --execute` and the old executor behind it | buys that nothing will ever sell. `paper_trade.py` replaced it | Low. Some tests use it |
| `OVERNIGHT-2026-12-31.md` and this file | one-time logs | None |

**Do not delete** the bot's `master` branch yet. It holds 11 files that `main` lacks: early versions of the scripts now in `toolkit/`, and three documents (`docs/backtest.md`, `docs/eval-reporting.md`, `docs/prediction-loop.md`).

The list in [`OVERNIGHT-2026-12-31.md`](OVERNIGHT-2026-12-31.md) still stands.
