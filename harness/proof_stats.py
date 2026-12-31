"""
proof_stats.py — small, dependency-free statistics for the PROOF harness.

Standard library only. Every function here is pure and deterministic (the
bootstrap uses a fixed seed), so the harness's claims (judge agreement, judge
consistency, confidence intervals) are themselves testable — see
toolkit/tests/test_proof_stats.py.

The "human" arguments below are the reference labels. The math is the same
whoever wrote them, but the conclusion is not: against model-written labels
these numbers say how far two models agree, not whether the judge is right.

Why these specific functions:
  - cohen_kappa / confusion / agreement_rate  -> "who validates the validators":
    measure how well the LLM judge agrees with the labels before trusting it.
  - wilson_interval                            -> "eval statistics": a score off
    ~30 examples has a wide CI; report it, don't trust a single number.
  - passk                                      -> repeated runs on an identical
    input: did ALL k pass, and did all k agree. It describes whatever was re-run.
    Re-running only the judge measures the judge, not the trading pipeline.
  - mcnemar_exact / kappa_diff_interval        -> is judge (or rubric) A really
    better than B on the same items, or is the sample too small to tell.
  - pearson                                    -> agreement on the raw 0..1 scale,
    not just the pass/fail threshold.
"""
import math
import random


def agreement_rate(human, judge):
    """Fraction of items where the two binary label lists agree."""
    if not human:
        return 0.0
    return sum(1 for h, j in zip(human, judge) if h == j) / len(human)


def confusion(human, judge):
    """Confusion of judge-pass vs label-pass (the label counts as the right answer).

    Returns dict with tp/fp/tn/fn plus precision/recall/f1, where "positive"
    means PASS. fp = judge passed something labeled fail (the dangerous one
    for a trading bot — a bad signal waved through).
    """
    tp = fp = tn = fn = 0
    for h, j in zip(human, judge):
        if h and j:
            tp += 1
        elif not h and j:
            fp += 1
        elif not h and not j:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def cohen_kappa(human, judge):
    """Cohen's kappa for two binary raters. 1.0 = perfect, 0.0 = chance-level.

    More honest than raw agreement: if 90% of items pass, a judge that blindly
    says "pass" scores 0.9 agreement but kappa ~0. Rule of thumb for trusting a
    judge: kappa > 0.6 (substantial), > 0.8 (almost perfect).
    """
    n = len(human)
    if n == 0:
        return 0.0
    po = agreement_rate(human, judge)
    p_h = sum(human) / n          # label pass rate
    p_j = sum(judge) / n          # judge's pass rate
    pe = p_h * p_j + (1 - p_h) * (1 - p_j)
    if pe >= 1.0:                 # both raters unanimous & identical -> perfect
        return 1.0
    return (po - pe) / (1 - pe)


def wilson_interval(successes, n, z=1.96):
    """Wilson score interval for a binomial proportion. Returns (lo, hi).

    Preferred over the normal approximation for the small N (~30) and the
    extreme rates (near 0/1) typical of eval sets. Default z=1.96 -> 95%.
    With no data every rate is still possible, so n=0 gives (0, 1).
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def passk(per_item_runs):
    """Pass rates and verdict consistency over identical-input repeats.

    `per_item_runs` is a list of lists of booleans: one inner list per item,
    each holding the pass/fail of k repeated runs on that SAME input.

    Returns dict:
      k           - runs per item (must be uniform)
      pass_hat_1  - mean single-run pass rate
      pass_k      - fraction of items that passed on ALL k runs
      consistency - fraction of items where all k runs gave the SAME verdict

    Only `consistency` ignores how good the items are. An item that fails every
    run is perfectly consistent, yet it lowers both pass rates.
    """
    items = [r for r in per_item_runs if r]
    if not items:
        return {"k": 0, "pass_hat_1": 0.0, "pass_k": 0.0, "consistency": 0.0,
                "n_items": 0}
    ks = {len(r) for r in items}
    if len(ks) != 1:
        raise ValueError(f"non-uniform run counts per item: {sorted(ks)}")
    k = ks.pop()
    total_runs = sum(len(r) for r in items)
    pass_hat_1 = sum(sum(r) for r in items) / total_runs
    pass_k = sum(1 for r in items if all(r)) / len(items)
    consistency = sum(1 for r in items if len(set(r)) == 1) / len(items)
    return {"k": k, "pass_hat_1": pass_hat_1, "pass_k": pass_k,
            "consistency": consistency, "n_items": len(items)}


# Fewest one-sided disagreements that can reach p < 0.05 in the exact test:
# 2 * 0.5**6 = 0.031, while five give 0.0625 at best.
MIN_DISCORDANT = 6


def mcnemar_exact(human, judge_a, judge_b):
    """Exact two-sided McNemar test: is A right more often than B on the same items?

    Only items where exactly one judge matches the label carry information.
    Under "no difference" each of those is a coin flip, so p is a binomial tail.
    Returns {"a_only", "b_only", "p"}: items only A / only B got right.
    """
    a_only = b_only = 0
    for h, a, b in zip(human, judge_a, judge_b):
        if a == h and b != h:
            a_only += 1
        elif b == h and a != h:
            b_only += 1
    n = a_only + b_only
    tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1))
    return {"a_only": a_only, "b_only": b_only, "p": min(1.0, 2 * tail / 2 ** n)}


def kappa_diff_interval(human, judge_a, judge_b, n_boot=5000, seed=0):
    """Paired bootstrap 95% interval for kappa(A) - kappa(B). Returns (lo, hi).

    Each resample draws items once and scores BOTH judges on them, so item
    difficulty cancels out. Resamples whose labels are all pass or all fail are
    skipped, because kappa says nothing there. Returns None if none are usable.
    """
    rng = random.Random(seed)
    n = len(human)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        h = [human[i] for i in idx]
        if len(set(h)) < 2:
            continue
        diffs.append(cohen_kappa(h, [judge_a[i] for i in idx])
                     - cohen_kappa(h, [judge_b[i] for i in idx]))
    if not diffs:
        return None
    diffs.sort()
    last = len(diffs) - 1
    return (diffs[math.floor(0.025 * last)], diffs[math.ceil(0.975 * last)])


def pearson(xs, ys):
    """Pearson correlation between two equal-length numeric lists, in [-1, 1].

    Used to check judge vs label agreement on the raw 0..1 score, not just the
    thresholded pass/fail. Returns 0.0 if either series has no variance.
    """
    n = len(xs)
    # Compare values, not the variance: rounding makes the variance of [0.1] * 3 tiny
    # instead of 0, and dividing by it returned -1.0.
    if n != len(ys) or len(set(xs)) < 2 or len(set(ys)) < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return 0.0
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
