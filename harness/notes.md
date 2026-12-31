---
tags:
- ai-evals
- project
- ai-trading-bot
---
# Project note — PROOF harness (Week 4)

Stands in for the `repos/ai-trading-bot/notes.md` capture step in
[`../learning-path.md`](../learning-path.md): the harness lives here, in the
evals repo, because it's a reusable methodology — point it at real
ai-trading-bot signals by swapping `golden_signals.jsonl`.

## What this proves (corrected 2026-12-31)

This note used to say the harness judged against a "hand-labeled golden set" and
"validated the judge against the human labels". Neither was true: a model wrote
the 30 cases and their labels. What exists is a working harness, a real judge that
agrees with model-written labels (kappa 0.86), and 40 real rationales (41 log rows)
waiting for a person. The judge is **not validated** until those are labeled.

## Gotchas hit (the capture the learning-path asks for)

- **Faithfulness is unmeasurable without ground truth.** This is exactly what
  `criteria/finance-eod-recap.md` flagged after its first live run (a recap
  scored 0.15 because the judge had no data to verify against). The fix is
  structural, not prompt-tuning: hand the judge the `market_data` alongside the
  rationale. The golden set bakes the ground truth into every row so the
  faithfulness axis actually bites.
- **Raw agreement lies; use kappa.** The golden set is ~47% pass, so a judge
  that blindly failed everything would still post ~53% agreement. Cohen's κ
  corrects for that chance baseline — it's the number to gate on, not agreement.
- **The dangerous error is asymmetric.** A false-fail wastes a good signal; a
  **false-pass** wages capital on a bad one. The harness surfaces false-passes
  separately and the verdict refuses to bless a judge that produced any.
- **An easy golden set flatters the judge.** Qwen spread its scores from 0.0 to 0.8 on
  the synthetic cases and matched 28 of 30 labels. On the real rationales it gave 35
  of 40 exactly 0.6. Invented failures are obvious; real ones are not. Expect to need
  a stronger judge than a 7B model.
- **You cannot guess which cases are borderline.** The rows written to be
  borderline (`sig-011`, `sig-023`, `sig-030`) were stable. The real judge flipped
  on `sig-001`, `sig-009` and `sig-010`, and disagreed with the labels on `sig-010`
  and `sig-014`. Find borderline cases by running the judge, not by writing them.
- **pass^k on a judge measures the judge.** Repeating the judge on a fixed
  rationale says how consistent the *judge* is, not the trading pipeline. It also
  needs a temperature above 0, or every repeat is identical. At 0.7, Qwen gave the
  same verdict in all 3 runs on 27 of 30 cases.
- **The judge can catch the labeler.** On `sig-001` Qwen objected to a "1180
  resistance" that is not in the source data. It was right: the same fault had
  failed `sig-030`. The rubric demanded a level and then penalized it.
- **Use code for what code can check.** `numeric_check.py` checked 212 numbers
  for free: 171 match, 41 cannot be checked, 0 contradict. Keep the LLM judge for reasoning and calibration.
- **Faithful is not the same as right.** The real analyst never contradicted the 171 numbers
  that could be checked, and was right on direction 13 times out of 40.

## Next

- Label the 40 real rationales with `label_sheet.html`, then run `validate` on them.
  That is the first number here that would mean something.
- After that, promote `who-validates-the-validators` in the KB.
