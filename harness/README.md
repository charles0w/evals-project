# PROOF harness: evaluating ai-trading-bot's rationales

Takes one real output (the short rationale the bot's LLM analyst writes for each stock) and asks two questions: is the rationale any good, and can the judge that says so be trusted?

> **Correction, 2026-12-31.** This page used to call `golden_signals.jsonl` "hand-labeled". It was not. An AI model (Claude) wrote both the 30 cases and their labels. Every row now says so in `label_source`, and the harness will not call a judge trustworthy until a person has done the labeling.

## Where things stand

| Question | Answer |
|---|---|
| Does an independent judge agree with the synthetic labels? | Yes. Qwen2.5-7B: 28 of 30, kappa 0.86, no false passes |
| Does that validate the judge? | **No.** Both sides are models. They could share the same mistakes |
| Is the judge consistent with itself? | Same verdict in all 3 runs on 27 of 30 cases (temperature 0.7) |
| Are the bot's real rationales numerically faithful? | Yes. 212 numbers in 41 rationales: 171 match the rebuilt data, 41 cannot be checked, 0 contradict it |
| Does being faithful make the calls right? | No. See [error-analysis](../knowledge-base/error-analysis.md) |

**The missing piece is about 40 human labels.** Open [`label_sheet.html`](label_sheet.html) on a phone or laptop, tap Pass / Fail / Unsure on each real rationale, press Export, then:

```bash
python harness/build_real_set.py --merge labels.jsonl
python harness/proof_harness.py validate --golden harness/real_rationales.jsonl
```

The page hides how each trade turned out and what the judge thought, so neither can sway you.

## Run it

```bash
# Replay the recorded Qwen scores. No key, no model.
python harness/proof_harness.py validate --scores harness/results/qwen2.5-7b_synthetic_v1.jsonl

# Call a judge yourself, caching each score so an interrupted run can resume.
python harness/proof_harness.py validate --out my_scores.jsonl
python harness/proof_harness.py passk --k 3 --out my_repeats.jsonl     # needs temperature above 0

# Did a new rubric or judge really do better? Paired test on the same cases.
python harness/proof_harness.py compare A.jsonl B.jsonl

# Check the numbers in the real rationales against the data, without an LLM.
python harness/numeric_check.py
```

Set a judge with `ANTHROPIC_API_KEY`, or with `EVAL_JUDGE_URL` and `EVAL_JUDGE_KEY` for any OpenAI-compatible server, including a local one (see [`../.env.example`](../.env.example)). Use a different model family from the one that wrote the text. Add `--mock` to exercise the code offline: mock numbers say nothing about any judge.

## Reading the output

- **Label source** comes first. Agreement with `synthetic-model` labels is agreement between two models, whatever the kappa.
- **False pass** means the judge approved something labeled a fail. For a trading bot that is the expensive mistake.
- **A judge can be trusted** only with human labels, at least 30 cases of both kinds, kappa of 0.6 or more, and no false passes.
- **`passk` measures the judge, not the bot.** It asks whether the judge repeats itself.
- **`compare` often says "too small to tell".** That is a real answer. Rubric v2 against v1 differed on 2 of 30 cases.

## Two rubrics

[`v1`](rubrics/signal-rationale-v1.txt) contradicts itself: it asks for a next-day level, then penalizes any level that is not in the source data. Qwen noticed on the very first case. [`v2`](rubrics/signal-rationale-v2.txt) separates facts, which must match the data, from plans, which need not. On these 30 cases the two are indistinguishable.

## Files

| File | What |
|---|---|
| `golden_signals.jsonl` | 30 synthetic cases, model-written and model-labeled. Good for testing the harness |
| `real_rationales.jsonl` | 41 real rationales with rebuilt source data. **Waiting for human labels** |
| `label_sheet.html` | the labeling page |
| `proof_harness.py`, `proof_stats.py` | `validate`, `passk`, `compare`, and the tested statistics behind them |
| `numeric_check.py` | number-by-number faithfulness check, no LLM |
| `build_real_set.py` | rebuilds the real set (needs numpy, pandas and the research panel) and merges labels |
| `results/` | recorded judge scores |
| `notes.md` | project log |
