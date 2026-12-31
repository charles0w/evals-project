---
title: Production Monitoring (Silence Is a Failure Mode)
type: technique
domain: agent-eval
summary: "Offline evals tell you an agent was good; monitoring tells you it is still
  running and still good. The check people forget is the simplest one: has anything
  new arrived? A dead agent keeps its last score forever."
source: https://github.com/charles0w/ai-trading-bot/pull/1
tags:
- eval-kb
- monitoring
- agent-eval
- technique
---
# Production Monitoring (Silence Is a Failure Mode)

**TL;DR:** A rolling score cannot see an agent that stopped. Check three things in this order: is it producing output, is each layer working, and only then, is the output any good.

## What it is

Three alarms, cheapest first:

1. **Silence.** Days since the newest record. No statistics needed.
2. **Layer health.** Did every component run, or did one fail and take the others with it?
3. **Drift.** Has the rolling score left its baseline by more than noise? Use a Wilson interval, not the bare number (see eval-statistics).

`rolling_eval_window()` in [`toolkit/ceo_report.py`](../toolkit/ceo_report.py) does the first and third.

## Why it matters / when to use

This one is from life. ai-trading-bot's LLM key ran out of credit in mid-September 2026. The pipeline called the LLM before it logged anything, so the ML layer, which was healthy, stopped logging as well. For 105 days the weekly report printed the same line: 190 predictions, 44.7% hit rate (38 of the 190 from an older method). It missed an entire earnings season.

Three separate safeguards failed:

- **The alarm was already ringing.** Daily runs had been red since August 14 over an unrelated dashboard login. A permanently red light carries no information.
- **The watcher died with the patient.** The report did show "days since newest entry", climbing to 105, but as one row in a table with no limit attached. Turning it into a warning was left to a narrative written by the same LLM, whose account had run out of credit.
- **The number looked alive.** "44.7%" under a fresh date reads as this week's result. It was September's.

## Gotchas

- **Compute alarms, never narrate them.** An LLM may explain a problem. It must not be the thing that detects it.
- **Fail layers independently.** One dead component should cost you that component's data and nothing else.
- **Fix or silence a known failure the same day.** Otherwise it hides the next one.
- **Give the age of the data a limit.** Showing it is not enough: this report showed it for 15 weeks.
- **A partial fix can hide the outage better.** Once the ML layer logged on its own again, an LLM-only failure would have looked healthy. The run now fails on it, after the data is saved.

## Source & related

- Primary: the incident and its fix, [ai-trading-bot PR #1](https://github.com/charles0w/ai-trading-bot/pull/1)
- Related: eval-statistics · trajectory-eval · two-tool-stack
