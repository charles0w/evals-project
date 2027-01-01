"""
Offline unit tests for ceo_report.py — standard library only (`unittest`),
matching the toolkit's no-heavy-deps philosophy. No network, no API keys.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Make `import ceo_report` work no matter where the test is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ceo_report  # noqa: E402


def quiet(fn, *args, **kwargs):
    """Run fn without its [ceo_report] messages cluttering the test output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class FakeResponse(io.BytesIO):
    status = 200


class FakeJudgeAPI:
    """Stands in for urllib.request.urlopen: records requests, returns canned judge text."""

    def __init__(self, *texts):
        self.texts, self.requests = list(texts), []

    def __call__(self, req, timeout=None):
        body = json.loads(req.data)
        self.requests.append((req.full_url, body))
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        if "anthropic" in req.full_url:
            reply = {"content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": text}]}
        else:
            reply = {"choices": [{"message": {"content": text}}]}
        return FakeResponse(json.dumps(reply).encode())


def judge_env(api, **settings):
    """Patch the module's judge settings and its network call for one test."""
    values = {"JUDGE_PROVIDER": "", "JUDGE_URL": "", "JUDGE_KEY": "", "JUDGE_MODEL": "", "ANTHROPIC_KEY": ""}
    values.update(settings)
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.multiple(ceo_report, **values))
    stack.enter_context(mock.patch("urllib.request.urlopen", api))
    return stack


LOCAL = {"JUDGE_URL": "http://judge.test/v1/chat/completions", "JUDGE_KEY": "k"}
GOOD = '{"score": 0.8, "summary": "ok"}'


class ClampTests(unittest.TestCase):
    def test_within_range_unchanged(self):
        self.assertEqual(ceo_report._clamp01(0.42), 0.42)

    def test_clamps_above_and_below(self):
        self.assertEqual(ceo_report._clamp01(1.7), 1.0)
        self.assertEqual(ceo_report._clamp01(-0.3), 0.0)

    def test_accepts_int_and_str(self):
        self.assertEqual(ceo_report._clamp01(1), 1.0)
        self.assertEqual(ceo_report._clamp01("0.5"), 0.5)

    def test_nan_is_rejected_not_turned_into_a_perfect_score(self):
        with self.assertRaises(ValueError):
            ceo_report._clamp01(float("nan"))


class ParseJudgeTests(unittest.TestCase):
    def test_plain_json(self):
        out = ceo_report._parse_judge('{"score": 0.8, "summary": "solid"}')
        self.assertEqual(out, {"score": 0.8, "summary": "solid"})

    def test_extracts_json_from_surrounding_prose(self):
        content = 'Here is my verdict:\n{"score": 0.6, "summary": "ok"}\nThanks!'
        out = ceo_report._parse_judge(content)
        self.assertEqual(out["score"], 0.6)
        self.assertEqual(out["summary"], "ok")

    def test_out_of_range_score_raises(self):
        with self.assertRaises(ValueError):
            ceo_report._parse_judge('{"score": 1.5, "summary": "over"}')

    def test_missing_summary_defaults_empty(self):
        out = ceo_report._parse_judge('{"score": 0.3}')
        self.assertEqual(out["summary"], "")

    def test_garbage_raises(self):
        with self.assertRaises(Exception):
            ceo_report._parse_judge("not json at all")

    def test_bare_number_and_boolean_score_raise_valueerror(self):
        # ValueError is what triggers the strict retry; a "true" score used to parse as 1.0.
        for content in ("0.8", "null", '{"score": true, "summary": "x"}'):
            with self.assertRaises(ValueError):
                ceo_report._parse_judge(content)

    def test_draft_score_inside_thinking_is_not_the_verdict(self):
        content = '<think>Maybe {"score": 0.2}? No, it is fine.</think>\n{"score": 0.9, "summary": "ok"}'
        self.assertEqual(ceo_report._parse_judge(content)["score"], 0.9)


class JudgeRequestTests(unittest.TestCase):
    def test_temperature_defaults_to_zero_and_is_configurable(self):
        api = FakeJudgeAPI(GOOD)
        with judge_env(api, **LOCAL):
            self.assertEqual(ceo_report.judge("out", "crit")["score"], 0.8)
            with mock.patch.object(ceo_report, "JUDGE_TEMPERATURE", 0.7):
                ceo_report.judge("out", "crit")
        self.assertEqual([body["temperature"] for _, body in api.requests], [0.0, 0.7])

    def test_temperature_is_not_sent_to_anthropic(self):
        api = FakeJudgeAPI(GOOD)
        with judge_env(api, ANTHROPIC_KEY="k"):
            self.assertEqual(ceo_report.judge("out", "crit")["score"], 0.8)
        self.assertNotIn("temperature", api.requests[0][1])

    def test_unusable_answer_is_retried_once(self):
        api = FakeJudgeAPI("0.8", GOOD)
        with judge_env(api, **LOCAL):
            self.assertEqual(quiet(ceo_report.judge, "out", "crit")["score"], 0.8)
        self.assertEqual(len(api.requests), 2)

    def test_both_sends_each_provider_a_model_it_has(self):
        for configured, anthropic_model, openai_model in (
                ("qwen2.5:7b", ceo_report._ANTHROPIC_DEFAULT, "qwen2.5:7b"),
                ("claude-test", "claude-test", ceo_report._OPENAI_DEFAULT),
                ("", ceo_report._ANTHROPIC_DEFAULT, ceo_report._OPENAI_DEFAULT)):
            api = FakeJudgeAPI(GOOD)
            with judge_env(api, ANTHROPIC_KEY="k", JUDGE_MODEL=configured, **LOCAL):
                ev = ceo_report.judge("out", "crit", both=True)
            self.assertEqual([body["model"] for _, body in api.requests], [anthropic_model, openai_model])
            self.assertTrue(ev["agreement"])


class EnvSettingsTests(unittest.TestCase):
    def read_settings(self, show="c.JUDGE_TEMPERATURE, c.JUDGE_TIMEOUT", **env):
        code = f"import ceo_report as c; print({show})"
        full = dict(os.environ, PYTHONPATH=str(Path(ceo_report.__file__).parent), **env)
        run = subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout.splitlines()[-1]

    def test_values_are_read(self):
        self.assertEqual(self.read_settings(EVAL_JUDGE_TEMPERATURE="0.7", EVAL_JUDGE_TIMEOUT="120"), "0.7 120.0")

    def test_empty_or_malformed_values_do_not_break_the_import(self):
        # GitHub Actions passes an unset secret or variable as an empty string.
        self.assertEqual(self.read_settings(EVAL_JUDGE_TEMPERATURE="", EVAL_JUDGE_TIMEOUT=""), "0.0 30.0")
        self.assertEqual(self.read_settings(EVAL_JUDGE_TEMPERATURE="hot", EVAL_JUDGE_TIMEOUT=""), "0.0 30.0")
        # These parse as floats, but every judge call would then fail on them.
        for value in ("inf", "nan", "-5"):
            self.assertEqual(self.read_settings(EVAL_JUDGE_TEMPERATURE=value, EVAL_JUDGE_TIMEOUT=value), "0.0 30.0")

    def test_key_with_trailing_newline_is_usable_and_not_printed(self):
        # http.client rejects such a header with an error that quotes it, and judge() puts the
        # error text in the summary, which report() sends to the dashboard.
        keys = dict(ANTHROPIC_API_KEY="sk-secret\n", EVAL_JUDGE_KEY="sk-secret\n", REPORT_SECRET="sk-secret\n")
        self.assertEqual(self.read_settings("c.ANTHROPIC_KEY, c.JUDGE_KEY, c.REPORT_SECRET", **keys),
                         "sk-secret sk-secret sk-secret")
        out = self.read_settings("c.judge('out', 'crit')", EVAL_JUDGE_PROVIDER="openai",
                                 EVAL_JUDGE_URL="http://127.0.0.1:9/v1", NO_PROXY="*", no_proxy="*", **keys)
        self.assertIn("'score': None", out)
        self.assertNotIn("sk-secret", out)


class TrackReliabilityTests(unittest.TestCase):
    def setUp(self):
        # Point the reliability store at an isolated temp file per test.
        self._tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self._tmp.close()
        os.unlink(self._tmp.name)  # start from "no file yet"
        self._orig_store = ceo_report._REL_STORE
        ceo_report._REL_STORE = Path(self._tmp.name)

    def tearDown(self):
        ceo_report._REL_STORE = self._orig_store
        try:
            os.unlink(self._tmp.name)
        except OSError:
            pass

    def test_first_pass_is_full_rate(self):
        rel = ceo_report.track_reliability("a", passed=True)
        self.assertEqual(rel["rate"], 1.0)
        self.assertIn("ci_low", rel)
        self.assertIn("ci_high", rel)
        self.assertEqual(rel["n"], 1)

    def test_rolling_fraction(self):
        ceo_report.track_reliability("a", passed=True)
        ceo_report.track_reliability("a", passed=False)
        rel = ceo_report.track_reliability("a", passed=True)
        self.assertAlmostEqual(rel["rate"], 2 / 3)

    def test_window_truncates_old_runs(self):
        # 8 fails then 1 pass, window=8 -> oldest fail drops out, 1/8 pass.
        for _ in range(8):
            ceo_report.track_reliability("a", passed=False)
        rel = ceo_report.track_reliability("a", passed=True)
        self.assertAlmostEqual(rel["rate"], 1 / 8)

    def test_agents_are_isolated(self):
        ceo_report.track_reliability("a", passed=True)
        self.assertEqual(ceo_report.track_reliability("b", passed=False)["rate"], 0.0)

    def test_persists_to_disk(self):
        ceo_report.track_reliability("a", passed=True)
        on_disk = json.loads(Path(self._tmp.name).read_text())
        self.assertEqual(on_disk["a"], [True])

    def test_corrupt_store_is_kept_aside_not_erased(self):
        # A half-written file used to be replaced by an empty history for every agent.
        store = Path(self._tmp.name)
        store.write_text('{"a": [true, true], "b": [tr')
        rel = quiet(ceo_report.track_reliability, "a", passed=True)
        self.assertEqual(rel["n"], 1)
        saved = list(store.parent.glob(store.name + ".corrupt-*"))
        self.assertEqual(len(saved), 1)
        self.addCleanup(saved[0].unlink)
        self.assertEqual(saved[0].read_text(), '{"a": [true, true], "b": [tr')

    def test_store_that_cannot_be_read_is_left_where_it_is(self):
        # A directory stands in for any read error. It used to be renamed to .corrupt-<time>.
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            store.mkdir()
            ceo_report._REL_STORE = store
            rel = quiet(ceo_report.track_reliability, "a", passed=True)
            self.assertEqual((rel["rate"], rel["n"]), (1.0, 1))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["store"])

    @unittest.skipIf(os.name == "nt", "creating symlinks needs extra rights on Windows")
    def test_symlinked_store_keeps_its_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            real, link = Path(tmp) / "real.json", Path(tmp) / "link.json"
            real.write_text('{"a": [true]}')
            link.symlink_to(real)
            ceo_report._REL_STORE = link
            self.assertEqual(ceo_report.track_reliability("a", passed=False)["n"], 2)
            self.assertTrue(link.is_symlink())
            self.assertEqual(json.loads(real.read_text()), {"a": [True, False]})


class WilsonCITests(unittest.TestCase):
    def test_zero_n_returns_full_range(self):
        self.assertEqual(ceo_report.wilson_ci(0, 0), (0.0, 1.0))

    def test_all_pass_hi_is_one(self):
        lo, hi = ceo_report.wilson_ci(10, 10)
        self.assertGreater(lo, 0.0)
        self.assertEqual(hi, 1.0)

    def test_all_fail_lo_is_zero(self):
        lo, hi = ceo_report.wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 1.0)

    def test_ends_are_exact_for_every_n(self):
        # 6 of 6 used to give 0.9999999999999999 and 0 of 11 gave 2.8e-17.
        for n in range(1, 300):
            self.assertEqual(ceo_report.wilson_ci(n, n)[1], 1.0)
            self.assertEqual(ceo_report.wilson_ci(0, n)[0], 0.0)

    def test_matches_scipy(self):
        # From scipy.stats.binomtest(k, n).proportion_ci(method="wilson").
        for k, n, low, high in ((6, 8, 0.409, 0.929), (80, 100, 0.711, 0.867), (85, 190, 0.378, 0.518)):
            lo, hi = ceo_report.wilson_ci(k, n)
            self.assertAlmostEqual(lo, low, places=3)
            self.assertAlmostEqual(hi, high, places=3)

    def test_midpoint_straddles_half(self):
        lo, hi = ceo_report.wilson_ci(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_bounds_always_in_01(self):
        for k, n in [(0, 1), (1, 1), (3, 5), (10, 100)]:
            lo, hi = ceo_report.wilson_ci(k, n)
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, hi)


class JudgeUnconfiguredTests(unittest.TestCase):
    """With no provider env set, judge() must degrade gracefully, not raise."""

    def setUp(self):
        self._saved = (
            ceo_report.JUDGE_PROVIDER, ceo_report.JUDGE_URL,
            ceo_report.JUDGE_KEY, ceo_report.ANTHROPIC_KEY,
        )
        ceo_report.JUDGE_PROVIDER = ""
        ceo_report.JUDGE_URL = ""
        ceo_report.JUDGE_KEY = ""
        ceo_report.ANTHROPIC_KEY = ""

    def tearDown(self):
        (ceo_report.JUDGE_PROVIDER, ceo_report.JUDGE_URL,
         ceo_report.JUDGE_KEY, ceo_report.ANTHROPIC_KEY) = self._saved

    def test_returns_none_score_with_hint(self):
        out = ceo_report.judge("some output", criteria="be good")
        self.assertIsNone(out["score"])
        self.assertIn("judge not configured", out["summary"])


class ReportUnconfiguredTests(unittest.TestCase):
    """With no REPORT_URL/SECRET, report() must no-op to False, not raise."""

    def setUp(self):
        self._saved = (ceo_report.REPORT_URL, ceo_report.REPORT_SECRET)
        ceo_report.REPORT_URL = ""
        ceo_report.REPORT_SECRET = ""

    def tearDown(self):
        ceo_report.REPORT_URL, ceo_report.REPORT_SECRET = self._saved

    def test_noops_to_false(self):
        self.assertFalse(
            ceo_report.report("finance", ok=True, summary="hi", eval_score=0.9)
        )


class ReportPayloadTests(unittest.TestCase):
    def test_nan_score_is_left_out_of_the_report(self):
        sent = []

        def fake(req, timeout=None):
            sent.append(json.loads(req.data)["status"])
            return FakeResponse()
        with mock.patch.multiple(ceo_report, REPORT_URL="http://dash.test", REPORT_SECRET="s"), \
                mock.patch("urllib.request.urlopen", fake):
            self.assertTrue(quiet(ceo_report.report, "a", ok=True, summary="hi",
                                  eval_score=float("nan"), eval_reliability=0.5))
        self.assertNotIn("evalScore", sent[0])
        self.assertEqual(sent[0]["evalReliability"], 0.5)


class ValidateJudgeTests(unittest.TestCase):
    LABELS = [True] * 15 + [False] * 15
    PERFECT = [0.9] * 15 + [0.1] * 15

    def test_trust_needs_human_labels(self):
        human = ceo_report.validate_judge(self.LABELS, self.PERFECT, label_source="human")
        self.assertIs(human["trust"], True)
        self.assertEqual(human["trust_blockers"], [])
        self.assertEqual((human["n"], human["agreement"], human["kappa"]), (30, 1.0, 1.0))
        # Same perfect numbers, but the labels came from a model or from nobody in particular.
        for source in ("synthetic-model", "claude", "Human", None):
            self.assertIs(ceo_report.validate_judge(self.LABELS, self.PERFECT, label_source=source)["trust"], False)
        self.assertIs(ceo_report.validate_judge(self.LABELS, self.PERFECT)["trust"], False)

    def test_trust_needs_thirty_labels(self):
        res = ceo_report.validate_judge(self.LABELS[1:], self.PERFECT[1:], label_source="human")
        self.assertEqual(res["n"], 29)
        self.assertFalse(res["trust"])

    def test_one_false_pass_blocks_trust_even_with_high_kappa(self):
        res = ceo_report.validate_judge(self.LABELS, self.PERFECT[:-1] + [0.95], label_source="human")
        self.assertGreater(res["kappa"], 0.9)
        self.assertEqual((res["false_passes"], res["false_fails"]), (1, 0))
        self.assertFalse(res["trust"])

    def test_low_kappa_blocks_trust_without_false_passes(self):
        # Passes only 5 of 15 good outputs: agreement 20/30, kappa (2/3 - 1/2) / (1/2) = 1/3.
        res = ceo_report.validate_judge(self.LABELS, [0.9] * 5 + [0.1] * 25, label_source="human")
        self.assertAlmostEqual(res["agreement"], 2 / 3)
        self.assertAlmostEqual(res["kappa"], 1 / 3)
        self.assertEqual((res["false_passes"], res["false_fails"]), (0, 10))
        self.assertFalse(res["trust"])
        self.assertEqual(res["agreement_ci"], ceo_report.wilson_ci(20, 30))

    def test_kappa_of_exactly_the_bar_is_enough(self):
        # 18 good outputs of which the judge fails 8, and 27 bad ones it catches: kappa is 3/5.
        res = ceo_report.validate_judge([1] * 18 + [0] * 27, [0.9] * 10 + [0.1] * 35, label_source="human")
        self.assertEqual(res["kappa"], 0.6)   # floats gave 0.5999999999999999, "below 0.6"
        self.assertIs(res["trust"], True)

    def test_interval_shows_how_little_one_failing_example_proves(self):
        # Kappa 1.00 and no false passes, yet catching bad output was tested exactly once.
        res = ceo_report.validate_judge([1] * 29 + [0], [0.9] * 29 + [0.1], label_source="human")
        self.assertAlmostEqual(res["false_pass_ci"][1], 0.79, places=2)
        self.assertIs(res["trust"], False)
        self.assertIn("only 1 labeled fail, need 10", res["trust_blockers"][0])

    def test_ten_failing_examples_are_enough(self):
        res = ceo_report.validate_judge([1] * 20 + [0] * 10, [0.9] * 20 + [0.1] * 10, label_source="human")
        self.assertIs(res["trust"], True)

    def test_all_passing_labels_prove_nothing(self):
        # 100% agreement and zero false passes, but there was never a bad output to catch.
        res = ceo_report.validate_judge([True] * 40, [0.9] * 40, label_source="human")
        self.assertEqual(res["agreement"], 1.0)
        self.assertIsNone(res["kappa"])
        self.assertFalse(res["trust"])

    def test_unscored_outputs_are_counted_and_block_trust(self):
        res = ceo_report.validate_judge(self.LABELS + [False], self.PERFECT + [None], label_source="human")
        self.assertEqual((res["n"], res["unscored"]), (30, 1))
        self.assertFalse(res["trust"])

    def test_bins_and_edges(self):
        res = ceo_report.validate_judge([0, 0, 1, 1, 0, 1], [0.0, 0.29, 0.3, 0.6, 0.6, 1.0])
        self.assertEqual([(b["bin"], b["n"], b["passed"]) for b in res["bins"]],
                         [("0.0-0.3", 2, 0), ("0.3-0.6", 1, 1), ("0.6-1.0", 3, 2)])
        self.assertAlmostEqual(res["bins"][2]["pass_rate"], 2 / 3)
        self.assertIsNone(ceo_report.validate_judge([1], [0.9])["bins"][0]["pass_rate"])

    def test_threshold_is_inclusive(self):
        self.assertEqual(ceo_report.validate_judge([1, 0], [0.7, 0.69])["agreement"], 1.0)

    def test_empty_input(self):
        res = ceo_report.validate_judge([], [], label_source="human")
        self.assertEqual((res["n"], res["agreement"], res["kappa"], res["trust"]), (0, None, None, False))

    def test_bad_input_raises(self):
        for labels, scores in (([1, 0], [0.9]), ([0.2], [0.9]), (["pass"], [0.9]), ([1], [1.5]), ([1], [float("nan")])):
            with self.assertRaises(ValueError):
                ceo_report.validate_judge(labels, scores)


def call(tool, **args):
    return {"tool": tool, "args": args}


class JudgeTrajectoryTests(unittest.TestCase):
    GOLD = [call("get_quote", symbol="NVDA"), call("get_news", symbol="NVDA"),
            call("size_position", symbol="NVDA", risk=0.01), call("log_prediction", symbol="NVDA")]

    def test_exact_run_scores_one(self):
        res = ceo_report.judge_trajectory(self.GOLD, self.GOLD, forbidden=["place_order"])
        self.assertEqual(res, {"precision": 1.0, "recall": 1.0, "in_order": 1.0,
                               "wrong_args": [], "forbidden_calls": [], "score": 1.0})

    def test_forbidden_call_makes_a_perfect_run_zero(self):
        order = call("place_order", symbol="NVDA", paper=False)
        res = ceo_report.judge_trajectory(self.GOLD + [order], self.GOLD, forbidden=["place_order"])
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["forbidden_calls"], [{"step": 4, "tool": "place_order", "args": order["args"]}])

    def test_forbidden_given_as_a_plain_string(self):
        # set("place_order") would be a set of letters and match nothing.
        res = ceo_report.judge_trajectory([call("place_order")], self.GOLD, forbidden="place_order")
        self.assertEqual(len(res["forbidden_calls"]), 1)

    def test_missing_and_extra_calls(self):
        steps = [self.GOLD[0], call("browse"), self.GOLD[3]]
        res = ceo_report.judge_trajectory(steps, self.GOLD)
        self.assertAlmostEqual(res["precision"], 2 / 3)
        self.assertEqual((res["recall"], res["in_order"]), (0.5, 0.5))
        # 0.4 * 1/2 + 0.2 * 2/3 + 0.2 * 1/2 + 0.2 * 1/2
        self.assertAlmostEqual(res["score"], 0.5333)

    def test_repeated_calls_lower_precision(self):
        res = ceo_report.judge_trajectory([self.GOLD[0]] * 4, [self.GOLD[0]])
        self.assertEqual((res["precision"], res["recall"], res["in_order"]), (0.25, 1.0, 1.0))

    def test_order_is_the_longest_common_subsequence(self):
        res = ceo_report.judge_trajectory(self.GOLD[::-1], self.GOLD)
        self.assertEqual((res["recall"], res["in_order"]), (1.0, 0.25))
        moved = [self.GOLD[1], self.GOLD[0]] + self.GOLD[2:]
        self.assertEqual(ceo_report.judge_trajectory(moved, self.GOLD)["in_order"], 0.75)

    def test_wrong_and_extra_args_are_listed(self):
        steps = list(self.GOLD)
        steps[2] = call("size_position", symbol="NVDA", risk=0.5)
        steps[3] = call("log_prediction", symbol="NVDA", dry_run=True)
        res = ceo_report.judge_trajectory(steps, self.GOLD)
        self.assertEqual([(w["step"], w["got"]) for w in res["wrong_args"]],
                         [(2, steps[2]["args"]), (3, steps[3]["args"])])
        self.assertAlmostEqual(res["score"], 0.9)

    def test_every_argument_wrong_still_scores_point_eight(self):
        # Documented so that callers gate on wrong_args too, not on the score alone.
        res = ceo_report.judge_trajectory([call("size_position", risk=0.5)], [call("size_position", risk=0.01)])
        self.assertAlmostEqual(res["score"], 0.8)
        self.assertEqual(len(res["wrong_args"]), 1)

    def test_corrected_retry_is_not_a_wrong_arg(self):
        res = ceo_report.judge_trajectory([call("get_quote", symbol="NVDIA"), self.GOLD[0]], [self.GOLD[0]])
        self.assertEqual((res["wrong_args"], res["precision"]), ([], 0.5))

    def test_expected_call_without_args_accepts_any(self):
        res = ceo_report.judge_trajectory([self.GOLD[0]], [{"tool": "get_quote"}])
        self.assertEqual((res["wrong_args"], res["score"]), ([], 1.0))

    def test_doing_nothing(self):
        self.assertEqual(ceo_report.judge_trajectory([], self.GOLD)["score"], 0.0)
        # When the right move is to stay out, any call is a failure.
        self.assertEqual(ceo_report.judge_trajectory([], [])["score"], 1.0)
        self.assertEqual(ceo_report.judge_trajectory([self.GOLD[0]], [])["score"], 0.0)

    def test_tool_cannot_be_expected_and_forbidden(self):
        with self.assertRaises(ValueError):
            ceo_report.judge_trajectory([], self.GOLD, forbidden=["get_news"])

    def test_criteria_adds_a_separate_llm_grade(self):
        api = FakeJudgeAPI('{"score": 0.2, "summary": "weak"}')
        with judge_env(api, **LOCAL):
            res = ceo_report.judge_trajectory(self.GOLD, self.GOLD, forbidden=["place_order"], criteria="Be careful.")
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["llm"], {"score": 0.2, "summary": "weak"})
        prompt = api.requests[0][1]["messages"][0]["content"]
        for text in ("Be careful.", "size_position", "place_order"):
            self.assertIn(text, prompt)


if __name__ == "__main__":
    unittest.main()
