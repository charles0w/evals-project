"""
Offline tests for the monitoring half of ceo_report.py: rolling_eval_window(),
track_prompt_version() and diff_versions(). Standard library only.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ceo_report  # noqa: E402


def make_rows(outcomes, newest):
    """One graded row per outcome, one per day, the last one on `newest`."""
    end = date.fromisoformat(newest)
    n = len(outcomes)
    return [{"date": (end - timedelta(days=n - 1 - i)).isoformat(), "correct": bool(ok)}
            for i, ok in enumerate(outcomes)]


class TempDirCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class SilentBotTests(TempDirCase):
    """The failure this function exists for.

    ai-trading-bot logged its last prediction on 2026-09-15. Its weekly report kept
    running and printed the same 44.7% hit rate (85 of 190) through 2026-12-29, 105 days
    later. The rows here are synthetic, built to have those totals and that last date.
    """

    def setUp(self):
        super().setUp()
        self.log = self.dir / "predictions.jsonl"
        rows = make_rows([i % 38 < 17 for i in range(190)], newest="2026-09-15")
        self.log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def check(self, today):
        return ceo_report.rolling_eval_window(self.log, window=190, baseline=0.447, today=today)

    def test_105_days_of_silence_is_flagged(self):
        res = self.check("2026-12-29")
        self.assertIs(res["silent"], True)
        self.assertEqual((res["newest"], res["days_since_newest"]), ("2026-09-15", 105))
        # The mean alone gives no hint: same number, no drift.
        self.assertEqual(round(res["mean"], 3), 0.447)
        self.assertIs(res["drift"], False)
        # Whoever prints one line sees the silence before the 44.7%.
        self.assertTrue(res["message"].startswith("SILENT: newest row is 105 days old (2026-09-15)"), res["message"])
        self.assertIn("44.7%", res["message"])

    def test_every_weekly_report_after_the_stop_is_flagged(self):
        day, flags, means = date(2026, 9, 21), [], set()
        while day <= date(2026, 12, 29):
            res = self.check(day)
            flags.append(res["silent"])
            means.add(res["mean"])
            day += timedelta(days=7)
        self.assertEqual(len(means), 1)
        self.assertEqual(flags, [True] * 15)

    def test_live_log_is_not_flagged(self):
        for today in ("2026-09-15", "2026-09-20"):   # 0 and exactly 5 days old
            self.assertIs(self.check(today)["silent"], False)
        self.assertIs(self.check("2026-09-21")["silent"], True)


class SilenceEdgeTests(TempDirCase):
    def test_no_rows_or_no_file_is_silence(self):
        for source in ([], self.dir / "missing.jsonl"):
            res = ceo_report.rolling_eval_window(source, today="2026-12-29", baseline=0.5)
            self.assertEqual((res["silent"], res["n"], res["mean"], res["drift"]), (True, 0, None, None))
            self.assertIn("SILENT", res["message"])

    def test_undated_rows_cannot_prove_life(self):
        res = ceo_report.rolling_eval_window([{"correct": True}, {"date": "soon", "correct": True}], today="2026-12-29")
        self.assertEqual((res["silent"], res["bad_dates"], res["n"]), (True, 2, 2))

    def test_far_future_date_does_not_hide_silence(self):
        rows = make_rows([1, 0, 1], "2026-09-15") + [{"date": "2062-09-15", "correct": True}]
        res = ceo_report.rolling_eval_window(rows, today="2026-12-29")
        self.assertEqual((res["silent"], res["newest"], res["bad_dates"]), (True, "2026-09-15", 1))

    def test_grading_that_stopped_shows_in_the_message(self):
        # Predictions keep arriving, so the log is not silent, but the mean is just as frozen.
        rows = make_rows([1, 0] * 25, "2026-09-15") + [{"date": "2026-12-28", "correct": None}]
        res = ceo_report.rolling_eval_window(rows, today="2026-12-29")
        self.assertEqual((res["silent"], res["newest"], res["newest_graded"]), (False, "2026-12-28", "2026-09-15"))
        self.assertIn("graded rows up to 2026-09-15", res["message"])

    def test_time_zone_slack(self):
        res = ceo_report.rolling_eval_window(make_rows([1], "2026-12-30"), today="2026-12-29")
        self.assertEqual((res["silent"], res["days_since_newest"]), (False, 0))

    def test_ungraded_rows_show_the_bot_is_alive(self):
        rows = make_rows([1, 0], "2026-12-20") + [{"date": "2026-12-28", "correct": None, "status": "open"}]
        res = ceo_report.rolling_eval_window(rows, today="2026-12-29")
        self.assertEqual((res["silent"], res["n"], res["mean"]), (False, 2, 0.5))

    def test_today_defaults_to_now(self):
        self.assertTrue(ceo_report.rolling_eval_window(make_rows([1], "2020-01-01"))["silent"])
        with self.assertRaises(ValueError):
            ceo_report.rolling_eval_window([], today="yesterday")

    def test_datetimes_and_another_date_field(self):
        rows = [{"ts": "2026-12-28T23:59:00+00:00", "correct": True}, {"ts": datetime(2026, 12, 27, 9), "correct": False}]
        res = ceo_report.rolling_eval_window(rows, today=date(2026, 12, 29), date_field="ts")
        self.assertEqual((res["silent"], res["newest"]), (False, "2026-12-28"))


class RollingWindowTests(TempDirCase):
    def test_window_takes_the_newest_rows_whatever_the_file_order(self):
        rows = make_rows([0] * 50 + [1] * 10, "2026-12-29")
        res = ceo_report.rolling_eval_window(rows[::-1], window=10, today="2026-12-29")
        self.assertEqual((res["mean"], res["n"], res["rows"]), (1.0, 10, 60))

    def test_rows_after_today_are_not_in_the_mean(self):
        # Misdated rows sort as the newest, so 50 of them used to be the whole window for good.
        rows = [{"date": "2062-01-01", "correct": False}] * 50 + make_rows([1] * 50, "2026-12-29")
        res = ceo_report.rolling_eval_window(rows, today="2026-12-29")
        self.assertEqual((res["mean"], res["n"], res["bad_dates"]), (1.0, 50, 50))
        # Asking about a past day must not average in what happened after it.
        rows = make_rows([1] * 30 + [0] * 30, "2026-12-29")
        self.assertEqual(ceo_report.rolling_eval_window(rows, window=30, today="2026-11-28")["mean"], 1.0)

    def test_perfect_record_is_not_drift_from_a_perfect_baseline(self):
        for n in range(1, 51):   # rounding in the interval flagged n = 6, 21, 31, 38, ...
            for outcome in (0, 1):
                res = ceo_report.rolling_eval_window(
                    make_rows([outcome] * n, "2026-12-29"), today="2026-12-29", baseline=float(outcome))
                self.assertIs(res["drift"], False)

    def test_drift_only_when_the_interval_excludes_the_baseline(self):
        rows = make_rows([1, 0, 0, 0] * 12 + [0, 0], "2026-12-29")   # 12 of 50
        res = ceo_report.rolling_eval_window(rows, today="2026-12-29", baseline=0.55)
        self.assertEqual((res["ci_low"], res["ci_high"]), ceo_report.wilson_ci(12, 50))
        self.assertIs(res["drift"], True)
        self.assertIn("DRIFT", res["message"])
        # 24% against 35% looks like a drop, but 50 rows cannot tell them apart.
        self.assertIs(ceo_report.rolling_eval_window(rows, today="2026-12-29", baseline=0.35)["drift"], False)
        self.assertIsNone(ceo_report.rolling_eval_window(rows, today="2026-12-29")["drift"])

    def test_improvement_is_drift_too(self):
        res = ceo_report.rolling_eval_window(make_rows([1] * 50, "2026-12-29"), today="2026-12-29", baseline=0.5)
        self.assertIs(res["drift"], True)

    def test_numeric_field(self):
        rows = [{"date": "2026-12-29", "score": s} for s in (0.2, 0.4, 0.9)]
        self.assertAlmostEqual(ceo_report.rolling_eval_window(rows, field="score", today="2026-12-29")["mean"], 0.5)

    def test_field_outside_0_1_raises(self):
        rows = [{"date": "2026-12-29", "return_pct": -2.28}]
        with self.assertRaises(ValueError):
            ceo_report.rolling_eval_window(rows, field="return_pct", today="2026-12-29")

    def test_window_must_be_positive(self):
        with self.assertRaises(ValueError):   # rows[-0:] would silently mean "every row"
            ceo_report.rolling_eval_window([], window=0)

    def test_bad_lines_are_counted_and_unicode_separators_survive(self):
        log = self.dir / "log.jsonl"
        good = json.dumps({"date": "2026-12-29", "correct": True, "why": "a\u2028b"}, ensure_ascii=False)
        log.write_text(good + '\n\n{"date": "2026-12-29", "corr', encoding="utf-8")
        res = ceo_report.rolling_eval_window(log, today="2026-12-29")
        self.assertEqual((res["n"], res["bad_lines"]), (1, 1))

    def test_damaged_bytes_do_not_stop_the_monitor(self):
        # A byte order mark hid the first row; a write cut off inside a character raised.
        log = self.dir / "log.jsonl"
        log.write_bytes(b'\xef\xbb\xbf{"date": "2026-12-29", "correct": true}\n{"date": "2026-12-29", "why": "\xe2\x80')
        res = ceo_report.rolling_eval_window(log, today="2026-12-29")
        self.assertEqual((res["n"], res["bad_lines"], res["silent"]), (1, 1, False))


class PromptVersionTests(TempDirCase):
    def setUp(self):
        super().setUp()
        self.store = self.dir / "prompts.json"

    def record(self, prompt, scores):
        for s in scores:
            res = ceo_report.track_prompt_version(prompt, s, store=self.store)
        return res["version"]

    def test_records_scores_per_version(self):
        ceo_report.track_prompt_version("Be strict.", 0.4, store=self.store)
        res = ceo_report.track_prompt_version("Be strict.\r\n", 0.6, store=self.store)   # same text, Windows checkout
        self.assertEqual((res["n"], res["mean"]), (2, 0.5))
        other = ceo_report.track_prompt_version("Be lenient.", 0.9, store=self.store)
        self.assertNotEqual(other["version"], res["version"])
        self.assertEqual(json.loads(self.store.read_text()), {res["version"]: [0.4, 0.6], other["version"]: [0.9]})

    def test_failed_judge_calls_are_not_recorded(self):
        res = ceo_report.track_prompt_version("p", None, store=self.store)
        self.assertEqual((res["n"], res["mean"]), (0, None))
        with self.assertRaises(ValueError):
            ceo_report.track_prompt_version("p", float("nan"), store=self.store)

    def test_corrupt_store_is_kept_aside(self):
        self.store.write_text("{oops")
        with contextlib.redirect_stdout(io.StringIO()):
            ceo_report.track_prompt_version("p", 0.5, store=self.store)
        self.assertEqual([p.read_text() for p in self.dir.glob("prompts.json.corrupt-*")], ["{oops"])

    def test_comparing_never_touches_the_file(self):
        # Pointed at the wrong file, diff_versions() used to rename it to .corrupt-<time>.
        log = self.dir / "predictions.jsonl"
        log.write_text('{"date": "2026-12-29"}\n{"date": "2026-12-30"}\n')
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            res = ceo_report.diff_versions("a", "b", store=log)
            ceo_report.track_prompt_version("p", None, store=log)
        self.assertEqual(res["verdict"], "not enough data")
        self.assertIn("not a score store", printed.getvalue())
        self.assertEqual([p.name for p in self.dir.iterdir()], ["predictions.jsonl"])

    def test_nine_scores_are_not_enough(self):
        a = self.record("a", [0.1, 0.2] * 5)
        b = self.record("b", [0.8, 0.9, 0.8] * 3)
        res = ceo_report.diff_versions(a, b, store=self.store)
        self.assertEqual((res["n_a"], res["n_b"], res["verdict"]), (10, 9, "not enough data"))
        self.assertIsNone(res["p"])
        unknown = ceo_report.diff_versions(a, "typo", store=self.store)
        self.assertEqual((unknown["n_b"], unknown["mean_b"], unknown["verdict"]), (0, None, "not enough data"))

    def test_welch_t_matches_a_hand_calculation(self):
        # a: mean 0.5, sample variance 10 * 0.01 / 9. b: mean 0.7, sample variance 20 * 0.04 / 19.
        a = self.record("a", [0.4, 0.6] * 5)
        b = self.record("b", [0.5, 0.9] * 10)
        res = ceo_report.diff_versions(a, b, store=self.store)
        t = 0.2 / ((0.1 / 9 / 10 + 0.8 / 19 / 20) ** 0.5)
        self.assertAlmostEqual(res["delta"], 0.2)
        self.assertAlmostEqual(res["t"], t)
        self.assertAlmostEqual(res["p"], 2 * NormalDist().cdf(-t))   # two-sided
        self.assertEqual((res["significant"], res["verdict"]), (True, "b scores higher"))
        back = ceo_report.diff_versions(b, a, store=self.store)
        self.assertAlmostEqual(back["t"], -t)
        self.assertEqual((back["p"], back["verdict"]), (res["p"], "b scores lower"))

    def test_small_noisy_difference_is_not_significant(self):
        a = self.record("a", [0.3, 0.7] * 6)
        b = self.record("b", [0.35, 0.75] * 6)
        res = ceo_report.diff_versions(a, b, store=self.store)
        self.assertEqual((res["significant"], res["verdict"]), (False, "no clear difference"))
        self.assertGreater(res["p"], 0.05)

    def test_constant_scores_cannot_be_tested(self):
        # A temperature-0 judge on one repeated input: no spread, so no test.
        a, b = self.record("a", [0.6] * 12), self.record("b", [0.8] * 12)
        res = ceo_report.diff_versions(a, b, store=self.store)
        self.assertEqual((res["p"], res["verdict"]), (None, "scores never vary, cannot test"))


if __name__ == "__main__":
    unittest.main()
