---
title: Error Analysis (Read the Outputs First)
type: technique
domain: llm-eval
summary: "Before tuning a rubric or a prompt, read a few dozen real outputs and name
  what goes wrong in plain words. Counting those names tells you what to fix, and it
  often shows that your metric was measuring something else."
source: https://hamel.dev/blog/posts/evals-faq/
tags:
- eval-kb
- error-analysis
- technique
---
# Error Analysis (Read the Outputs First)

**TL;DR:** ai-trading-bot's LLM analyst had a 32% hit rate. Reading its 40 rationales showed that only one of them was a fair test of the strategy.

## What it is

Read real outputs one by one, write down what is wrong in your own words, then group and count. Let the categories come from the data, not from your rubric. Thirty to fifty outputs are usually enough for the main groups to show.

## What 40 real rationales showed

All were written by claude-sonnet-4-6 between July and September 2026.

| Failure | How often | Whose fault |
|---|---|---|
| **Says "don't trade", gets logged as a trade call.** Conviction below the bot's own 0.5 threshold, with a direction attached | 36 of 40 | the prompt and the log |
| **Outside the strategy's window.** Written 6 to 27 days after the print, when the strategy covers days 1 to 5 | 28 of 40 | the pipeline: only the ML model had a window check |
| **Same print, asked again.** 40 calls cover 19 earnings reports, and one Microsoft report produced 8 | 21 repeats | the pipeline |
| **Repeats the recent move.** Direction matches the post-earnings return it was shown | 39 of 40 | the model |
| **Same fact, opposite meaning.** When realized volatility was above implied, it called the options "expensive" 9 times and "cheap" 3 times | 12 cases | the model |
| **Wrong number** | 0 of the 171 that could be checked (41 more could not, mostly SUE) | nobody |

Three of these are pipeline problems, not model problems. Only 1 of the 40 calls was both inside the window and above the bot's own threshold, so 32% says little about the strategy.

That does not excuse the calls. The low-conviction ones were right 11 times out of 36 and the late ones 7 out of 28, while "always up" was right half the time on the same rows.

## Why it matters / when to use

- **Fix what you counted, in order.** Here that means: log a low-conviction answer as "no call", check the window before paying for the LLM, and ask once per print. All three are cheap code changes.
- **Take arithmetic away from the LLM.** Whether options are rich or cheap is a ratio. Compute it and pass in the answer.
- **An accurate rationale is not a good forecast.** Checking the numbers alone would have found nothing wrong here.

## Gotchas

- Do it before tuning the rubric. Otherwise you polish a measure of the wrong thing.
- One reader has one set of blind spots. These categories came from an AI model reading an AI model's output, so check a sample yourself with [`label_sheet.html`](../harness/label_sheet.html).
- Do not turn 32% into a contrarian signal. 13 right out of 40 looks bad, but the 40 calls cover only 19 reports. Counting each report once, the true rate could be anywhere from 12% to 53%, which includes a coin flip.

## Source & related

- Primary: Hamel Husain, "LLM Evals: Everything You Need to Know" — https://hamel.dev/blog/posts/evals-faq/
- Data: [`harness/real_rationales.jsonl`](../harness/real_rationales.jsonl), [`harness/numeric_check.py`](../harness/numeric_check.py)
- Related: who-validates-the-validators · golden-datasets · production-monitoring
