"""
Offline unit tests for harness/proof_stats.py — stdlib unittest, no deps.

These cover the math the PROOF harness reports (agreement, kappa, Wilson CI,
pass^k, correlation, paired comparison), so the harness's claims are themselves under test.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import proof_stats as st  # noqa: E402


class AgreementTests(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(st.agreement_rate([True, False, True], [True, False, True]), 1.0)

    def test_half(self):
        self.assertEqual(st.agreement_rate([True, True], [True, False]), 0.5)

    def test_empty(self):
        self.assertEqual(st.agreement_rate([], []), 0.0)


class ConfusionTests(unittest.TestCase):
    def test_counts_and_rates(self):
        human = [True, True, False, False]
        judge = [True, False, True, False]  # tp, fn, fp, tn
        c = st.confusion(human, judge)
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(c["precision"], 0.5)
        self.assertAlmostEqual(c["recall"], 0.5)
        self.assertAlmostEqual(c["f1"], 0.5)

    def test_false_pass_is_fp(self):
        # judge passed (True) what human failed (False) -> fp, the dangerous case
        c = st.confusion([False], [True])
        self.assertEqual(c["fp"], 1)


class KappaTests(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertAlmostEqual(st.cohen_kappa([True, False, True, False],
                                              [True, False, True, False]), 1.0)

    def test_unanimous_identical_is_one(self):
        # both raters say pass for everything -> treat as perfect, not 0/0
        self.assertEqual(st.cohen_kappa([True, True, True], [True, True, True]), 1.0)

    def test_chance_level_near_zero(self):
        # 50/50 raters that agree only at chance -> kappa ~ 0
        human = [True, True, False, False]
        judge = [True, False, True, False]
        self.assertAlmostEqual(st.cohen_kappa(human, judge), 0.0, places=6)

    def test_better_than_chance_positive(self):
        human = [True, True, True, False, False, False]
        judge = [True, True, False, False, False, True]  # 4/6 agree
        self.assertGreater(st.cohen_kappa(human, judge), 0.0)

    def test_empty(self):
        self.assertEqual(st.cohen_kappa([], []), 0.0)


class WilsonTests(unittest.TestCase):
    def test_half_is_symmetric_around_half(self):
        lo, hi = st.wilson_interval(50, 100)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, places=2)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_bounds_clamped(self):
        lo, hi = st.wilson_interval(30, 30)  # 100% observed
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLess(lo, 1.0)  # CI is not degenerate at 1.0

    def test_smaller_n_wider_interval(self):
        lo_small, hi_small = st.wilson_interval(5, 10)
        lo_big, hi_big = st.wilson_interval(50, 100)
        self.assertGreater(hi_small - lo_small, hi_big - lo_big)

    def test_zero_n_rules_nothing_out(self):
        self.assertEqual(st.wilson_interval(0, 0), (0.0, 1.0))

    def test_known_value(self):
        # 0 of 16: hi = z^2 / (n + z^2) = 3.8416 / 19.8416
        self.assertAlmostEqual(st.wilson_interval(0, 16)[1], 0.19361, places=5)


class PassKTests(unittest.TestCase):
    def test_all_consistent_pass(self):
        r = st.passk([[True, True, True], [True, True, True]])
        self.assertEqual(r["k"], 3)
        self.assertAlmostEqual(r["pass_hat_1"], 1.0)
        self.assertAlmostEqual(r["pass_k"], 1.0)

    def test_flaky_item_drops_passk_not_pass1(self):
        # item A always passes; item B passes 2 of 3 -> pass@1 high, pass^3 = 0.5
        r = st.passk([[True, True, True], [True, False, True]])
        self.assertAlmostEqual(r["pass_hat_1"], 5 / 6)
        self.assertAlmostEqual(r["pass_k"], 0.5)

    def test_failing_every_time_is_consistent(self):
        # Items: always pass, always fail, flips. Same verdict in 2 of 3 items,
        # although only 1 of 3 passed every run.
        r = st.passk([[True, True], [False, False], [True, False]])
        self.assertAlmostEqual(r["consistency"], 2 / 3)
        self.assertAlmostEqual(r["pass_k"], 1 / 3)
        self.assertAlmostEqual(r["pass_hat_1"], 0.5)

    def test_nonuniform_raises(self):
        with self.assertRaises(ValueError):
            st.passk([[True, True], [True]])

    def test_empty(self):
        r = st.passk([])
        self.assertEqual(r["pass_k"], 0.0)
        self.assertEqual(r["consistency"], 0.0)
        self.assertEqual(r["n_items"], 0)


def _paired(a_only, b_only, both=0):
    """Labels plus two judges with the given numbers of one-sided wins."""
    labels = [True] * (a_only + b_only + both)
    judge_a = [True] * a_only + [False] * b_only + [True] * both
    judge_b = [False] * a_only + [True] * b_only + [True] * both
    return labels, judge_a, judge_b


class McNemarTests(unittest.TestCase):
    def test_six_to_nothing(self):
        # 2 * C(6,0) / 2^6 = 2/64
        r = st.mcnemar_exact(*_paired(6, 0))
        self.assertEqual((r["a_only"], r["b_only"]), (6, 0))
        self.assertAlmostEqual(r["p"], 0.03125)

    def test_one_to_four(self):
        # 2 * (C(5,0) + C(5,1)) / 2^5 = 12/32
        r = st.mcnemar_exact(*_paired(1, 4))
        self.assertEqual((r["a_only"], r["b_only"]), (1, 4))
        self.assertAlmostEqual(r["p"], 0.375)

    def test_even_split_is_capped_at_one(self):
        # 2 * (1 + 6 + 15 + 20) / 64 = 1.3125, which is not a probability
        self.assertEqual(st.mcnemar_exact(*_paired(3, 3))["p"], 1.0)

    def test_items_both_get_right_carry_no_information(self):
        self.assertAlmostEqual(st.mcnemar_exact(*_paired(6, 0, both=50))["p"], 0.03125)

    def test_no_disagreement(self):
        self.assertEqual(st.mcnemar_exact(*_paired(0, 0, both=4)),
                         {"a_only": 0, "b_only": 0, "p": 1.0})

    def test_correct_on_a_failing_item_counts(self):
        r = st.mcnemar_exact([False], [False], [True])  # A rightly failed it
        self.assertEqual((r["a_only"], r["b_only"]), (1, 0))

    def test_min_discordant_is_the_smallest_that_can_reach_significance(self):
        n = st.MIN_DISCORDANT
        self.assertLess(st.mcnemar_exact(*_paired(n, 0))["p"], 0.05)
        self.assertGreater(st.mcnemar_exact(*_paired(n - 1, 0))["p"], 0.05)


class KappaDiffIntervalTests(unittest.TestCase):
    def test_two_items_enumerated_by_hand(self):
        # Resamples of {pass, fail}: both-pass and both-fail are skipped. The rest
        # hold one of each, where A (perfect) has kappa 1 and B (always fail) 0.
        lo, hi = st.kappa_diff_interval([True, False], [True, False], [False, False])
        self.assertEqual((lo, hi), (1.0, 1.0))

    def test_identical_judges_never_differ(self):
        # Only true if both judges are scored on the SAME resample.
        labels = [True, False] * 5
        judge = [True, False, False, False, True, True, True, False, False, True]
        self.assertEqual(st.kappa_diff_interval(labels, judge, judge), (0.0, 0.0))

    def test_single_error_cannot_exclude_zero(self):
        # B's one miss is absent from (19/20)^20 = 36% of resamples, so the 2.5%
        # quantile of the difference is exactly 0.
        labels = [True, False] * 10
        judge_b = [False] + labels[1:]
        lo, hi = st.kappa_diff_interval(labels, labels, judge_b)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_swapping_judges_flips_the_sign(self):
        labels = [True, False] * 10
        judge_b = [False] + labels[1:]
        lo, hi = st.kappa_diff_interval(labels, judge_b, labels)
        self.assertLess(lo, 0.0)
        self.assertEqual(hi, 0.0)

    def test_no_usable_resample(self):
        self.assertIsNone(st.kappa_diff_interval([True, True], [True, True], [True, False]))
        self.assertIsNone(st.kappa_diff_interval([], [], []))


class PearsonTests(unittest.TestCase):
    def test_perfect_positive(self):
        self.assertAlmostEqual(st.pearson([1, 2, 3], [2, 4, 6]), 1.0)

    def test_perfect_negative(self):
        self.assertAlmostEqual(st.pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_no_variance_returns_zero(self):
        self.assertEqual(st.pearson([1, 1, 1], [1, 2, 3]), 0.0)

    def test_constant_decimals_have_no_correlation(self):
        # The mean of [0.1] * 3 rounds to something other than 0.1, so the computed
        # variance is tiny instead of 0. This used to return -1.0.
        self.assertEqual(st.pearson([0.1] * 3, [0.7] * 3), 0.0)

    def test_length_mismatch_returns_zero(self):
        self.assertEqual(st.pearson([1, 2], [1]), 0.0)


if __name__ == "__main__":
    unittest.main()
