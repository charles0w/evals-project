# Overnight log, 2026-12-29 to 12-31

What changed, what needs you, and what I would delete but did not. **Nothing was deleted, merged, traded or published.** You can remove this file once you have read it.

## Needs you

1. **Replace the Anthropic key in ai-trading-bot** (repo secret `ANTHROPIC_API_KEY`). It has been returning 401. The bot has logged nothing since September 15.
2. **Review [ai-trading-bot PR #1](https://github.com/charles0w/ai-trading-bot/pull/1)**, which stops one dead key from silencing the whole bot. Draft, 130 tests pass.
3. **Fix the dashboard secret** (`CEOS_REPORT_SECRET`), also 401. It has turned every daily run red since August 14, which is why nobody noticed the outage.
4. **Label about 40 rationales** with [`harness/label_sheet.html`](harness/label_sheet.html). It works on a phone. Without human labels the judge cannot be validated.
5. **Edit and publish** [`writeups/what-broke.md`](writeups/what-broke.md), if you want it public.

## Corrections to things I told you earlier

- The 30-case golden set in PR #2 was **not** hand-labeled. I wrote the cases and the labels. Every page that said otherwise is fixed.
- The mock numbers I quoted then (kappa 0.87, pass^5 of 30%) came from a fake judge built from those same labels. They meant nothing about a real judge.

## Changed in this repo

| Area | What |
|---|---|
| `research/` | New. 27 signals tested under pre-registered rules, an audit of the bot's model and ledger, an evidence table |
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
| ai-trading-bot: 18 recap and 21 morning-watch files in the repo root | Superseded by `trading/` and `data/` | Medium. They are your history, so move them to a folder instead |
| ai-trading-bot: `README.md` status line | Says "scoping. No code yet", which has not been true since June | Edit, not delete |

## Limits worth knowing

- Reddit and X refuse automated reading and no YouTube video was watched, so community coverage is thin. LunarCrush needs you to sign in again.
- FMP's earnings estimates need a higher plan, so earnings surprise here means year over year, not against analysts.
- The price data has no delisted companies.
- Background jobs were interrupted by several container restarts, which is why this took more than one night.
