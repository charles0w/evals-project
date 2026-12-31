# Overnight log, 2026-12-29 to 12-31

What changed, what needs you, and what I would delete but did not. **Nothing was deleted, merged or traded.** This repo is public, so everything here is already readable by anyone on this branch and in draft PR #3, including the draft write-up. Say so if you want any of it taken down.

## Needs you

1. **Add credit to the Anthropic account, then replace the key** (ai-trading-bot repo secret `ANTHROPIC_API_KEY`). The account ran out of credit in mid-September, and by late October the key itself was rejected. A new key alone will not help if the balance is still empty. The bot has logged nothing since September 15.
2. **Review [ai-trading-bot PR #1](https://github.com/charles0w/ai-trading-bot/pull/1)**, which stops one dead key from silencing the whole bot. Draft, 133 tests pass.
3. **Fix the dashboard secret** (`CEOS_REPORT_SECRET`), also 401. It has turned every daily run red since August 14, so a new failure looked the same as the old one.
4. **Label about 40 rationales** with `harness/label_sheet.html`. It works on a phone, but GitHub only shows its source code, so download the file and open it in a browser. Without human labels the judge cannot be validated. Expect this judge to do badly: it gave 35 of the 40 the same score, so a stronger model is probably needed.
5. **Edit [`writeups/what-broke.md`](writeups/what-broke.md)** before you share it anywhere. It is written in your voice but not by you.

## Corrections to things I told you earlier

- The 30-case golden set in PR #2 was **not** hand-labeled. I wrote the cases and the labels. Every page that said otherwise is fixed.
- During the night I called an average of ten signals "the first lead". It was a sign error in my code. Corrected, it fails.
- The mock numbers I quoted then (kappa 0.87, pass^5 of 30%) came from a fake judge built from those same labels. They meant nothing about a real judge.

## Changed in this repo

| Area | What |
|---|---|
| `research/` | New. 27 signals tested under rules fixed in advance, an audit of the bot's model and ledger, an evidence table |
| `harness/` | Real Qwen judge results, paired rubric comparison, number checker, 41 real rationales, labeling page, corrected docs |
| `toolkit/ceo_report.py` | `validate_judge`, `judge_trajectory`, `rolling_eval_window` (with a silence alarm), prompt version tracking, configurable timeout and temperature |
| `knowledge-base/` | Three notes: error analysis, production monitoring, backtest overfitting |
| Other | `pyproject.toml`, DeepEval wrapper, demo notebook, stricter CI, fixed README badge |

`next-steps.md` items 6 to 8 and 10 to 12 are built. Item 5 waits for your labels. Item 9 waits for your edit.

## Deletion candidates

Nothing here is urgent. Each line says why, so you can decide.

| What | Why it could go | Risk |
|---|---|---|
| `toolkit/examples/backtest.py`, function `_wilson_ci` | Duplicate of `ceo_report.wilson_ci` | None, if the import is swapped |
| `toolkit/examples/smoke_eval.py` | Posts made-up scores to the live dashboard; written for a one-time setup check | Low. Check that you no longer use it |
| `harness/golden_signals.jsonl` | Synthetic cases with model-written labels | **Keep for now.** CI depends on it. Retire it once the real set is labeled |
| `next-steps.md` | Mostly done | Low. Archive it instead |
| This file | A one-time log | None |
| ai-trading-bot: `README.md` status line | Says "scoping. No code yet", which has not been true since June | Edit, not delete |

**Do not delete:** the 18 recap and 21 morning-watch files in the root of ai-trading-bot. They are clutter, but they are the only copies: `trading/` starts where they stop. Moving them into `trading/` would be safe.

## Limits worth knowing

- Reddit and X refuse automated reading and no YouTube video was watched, so community coverage is thin. LunarCrush needs you to sign in again.
- FMP's earnings estimates need a higher plan, so earnings surprise here means year over year, not against analysts.
- The price data has no delisted companies. That could be hiding a real earnings drift, so the main test deserves a rerun on data that includes them (Sharadar and Norgate sell it; I have not checked prices).
- Background jobs were interrupted by several container restarts, which is why this took more than one night.
