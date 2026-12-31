"""
Offline tests for harness/proof_harness.py — stdlib unittest, no network, no keys.

The judge is replaced by a stub, so these cover the plumbing around it: label
provenance, the score cache, and what the harness is allowed to conclude.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HARNESS = Path(__file__).resolve().parents[2] / "harness"
sys.path.insert(0, str(HARNESS))
import proof_harness as ph  # noqa: E402

QWEN = HARNESS / "results" / "qwen2.5-7b_synthetic_v1.jsonl"


def run(*argv):
    """Run the CLI in-process. Returns (exit code or message, stdout)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            ph.main([str(a) for a in argv])
        except SystemExit as e:
            return e.code, out.getvalue()
    raise AssertionError("main() should always raise SystemExit")


def golden_row(i, passed, source="human"):
    row = {"id": f"x-{i}", "signal": "SPY", "market_data": f"SPY closed {i}.",
           "rationale": f"SPY closed at {i}.", "human_score": 0.9 if passed else 0.2,
           "human_pass": passed, "failure_mode": "none"}
    if source:
        row["label_source"] = source
    return row


def score_row(i, score, **extra):
    return dict({"id": f"x-{i}", "run": 0, "score": score, "summary": "s",
                 "model": "m", "rubric": "r"}, **extra)


class HarnessCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def judge(self, *results):
        """Stub the judge: a list of scores (None = failed call), or one callable."""
        side = results[0] if callable(results[0]) else [
            {"score": r, "summary": "ok" if r is not None else "judge error: boom"} for r in results]
        patcher = mock.patch.object(ph.ceo_report, "judge", side_effect=side)
        self.addCleanup(patcher.stop)
        return patcher.start()


class ShippedDataTests(HarnessCase):
    def test_every_shipped_label_is_declared_synthetic(self):
        items = ph.load_golden()
        self.assertEqual(len(items), 30)
        self.assertEqual({it["label_source"] for it in items}, {"synthetic-model"})

    def test_judge_never_sees_the_labels(self):
        for it in ph.load_golden():
            text = ph._payload(it)
            for leak in ("synthetic-model", "human_", it["note"]):
                self.assertNotIn(leak, text)

    def test_rubric_v1_is_frozen(self):
        # The cached Qwen scores were made with exactly this text. To change the
        # wording, add a new rubric file instead of editing v1.
        digest = hashlib.sha256(ph.DEFAULT_RUBRIC.read_bytes()).hexdigest()
        self.assertEqual(digest, "544d5c33d1963ea962b73f4a087197b782dd90fb7bd9fa11a936ba3f66e79025")

    def test_cached_qwen_scores_reproduce(self):
        code, out = run("validate", "--scores", QWEN)
        self.assertEqual(code, 0)
        self.assertIn("agreement          : 93.3%", out)
        self.assertIn("Cohen's kappa      : 0.86", out)
        self.assertIn("labeled fail): 0 of 16", out)
        self.assertIn("synthetic-model 30/30  (NOT human labels)", out)
        self.assertIn("agreement between two models", out)
        self.assertNotIn("trustworthy", out)


class VerdictTests(HarnessCase):
    """The smallest set that can be trusted, scored perfectly. Each test spoils one thing."""

    def validate(self, last_source="human", passing=15, n=30, scores=None):
        """Items below `passing` are labeled pass. `scores` overrides single scores by item."""
        golden = self.write("g.jsonl", [golden_row(i, i < passing, "human" if i < n - 1 else last_source)
                                        for i in range(n)])
        judged = {i: 0.9 if i < passing else 0.1 for i in range(n)}
        judged.update(scores or {})
        cached = self.write("s.jsonl", [score_row(i, s) for i, s in judged.items()])
        return run("validate", "--golden", golden, "--scores", cached)[1]

    def test_all_human_can_be_trusted(self):
        self.assertIn("Judge is trustworthy for gating (kappa 1.00, no false-passes in 15 failing",
                      self.validate())

    def test_one_label_that_is_not_human_is_enough_to_refuse(self):
        for source in ("synthetic-model", "Human", None):
            out = self.validate(source)
            self.assertNotIn("trustworthy", out, source)
            self.assertIn("agreement between two models", out, source)

    def test_human_labels_with_a_false_pass(self):
        out = self.validate(scores={15: 0.9})
        self.assertIn("NOT yet trustworthy", out)
        self.assertIn("[FALSE-PASS] x-15", out)

    def test_too_few_failing_items_is_not_blessed(self):
        out = self.validate(passing=29)
        self.assertIn("Too few failing items to decide", out)
        self.assertNotIn("Judge is trustworthy", out)

    def test_a_repeated_row_is_counted_once(self):
        rows = [golden_row(i, i < 15, "human") for i in range(31)]
        rows[30]["duplicate_of"] = "x-29"
        golden = self.write("g.jsonl", rows)
        cached = self.write("s.jsonl", [score_row(i, 0.9 if i < 15 else 0.1) for i in range(31)])
        out = run("validate", "--golden", golden, "--scores", cached)[1]
        self.assertIn("Leaving out 1 repeated row(s).", out)
        self.assertIn("in 15 failing", out)

    def test_incomplete_run_is_not_blessed(self):
        out = self.validate(n=31, scores={30: None})
        self.assertIn("Incomplete", out)
        self.assertNotIn("Judge is trustworthy", out)

    def test_too_few_items_are_not_blessed(self):
        self.assertIn("Too few items to decide", self.validate(n=29))
        self.assertIn("Too few items to decide", self.validate(n=2, passing=1))

    def test_one_sided_labels_are_not_blessed(self):
        # A judge that says the same thing every time would score 100% here.
        for passing, text in ((30, "no item is labeled fail"), (0, "every item is labeled fail")):
            out = self.validate(passing=passing)
            self.assertIn("Cannot tell — " + text, out)
            self.assertIn("Cohen's kappa      : n/a", out)
            self.assertNotIn("almost perfect", out)

    def test_unlabeled_rows_are_skipped_and_counted(self):
        extra = dict(golden_row(4, True, "unlabeled"), human_pass=None, human_score=None)
        golden = self.write("g.jsonl", [golden_row(i, i < 2) for i in range(4)] + [extra])
        cached = self.write("s.jsonl", [score_row(i, 0.9 if i < 2 else 0.1) for i in range(5)])
        out = run("validate", "--golden", golden, "--scores", cached)[1]
        self.assertIn("Skipping 1 unlabeled", out)
        self.assertIn("label source       : human 4/4", out)

    def test_pass_fail_label_without_a_score_is_enough(self):
        rows = [dict(golden_row(i, i < 2), human_score=None) for i in range(4)]
        cached = self.write("s.jsonl", [score_row(i, 0.9 if i < 3 else 0.1) for i in range(4)])
        code, out = run("validate", "--golden", self.write("g.jsonl", rows), "--scores", cached)
        self.assertEqual(code, 0)
        self.assertIn("label=fail", out)

    def test_text_instead_of_a_boolean_label_is_rejected(self):
        golden = self.write("g.jsonl", [dict(golden_row(0, True), human_pass="false")])
        self.assertIn("human_pass must be", run("validate", "--mock", "--golden", golden)[0])


class BadInputTests(HarnessCase):
    """Wrong files must stop with a message, not a traceback or a believable number."""

    def setUp(self):
        super().setUp()
        self.golden = self.write("g.jsonl", [golden_row(i, i < 1) for i in range(2)])

    def raw(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_golden_rows(self):
        cases = (
            (dict(golden_row(0, True), human_score="0.9"), "human_score must be"),
            (dict(golden_row(0, True), human_score=9), "human_score must be"),
            ({"id": "x-0", "signal": "SPY", "human_pass": True}, "missing market_data, rationale"),
            ({"human_pass": True}, "not a JSON object with an id"),
            ([1, 2], "not a JSON object with an id"),
        )
        for row, message in cases:
            self.assertIn(message, run("validate", "--mock", "--golden", self.write("bad.jsonl", [row]))[0])

    def test_empty_missing_and_non_utf8_golden(self):
        for path, message in ((self.raw("empty.jsonl", b""), "no labeled rows"),
                              (self.dir / "absent.jsonl", "cannot read"),
                              (self.raw("latin1.jsonl", b'{"id": "\xe9"}'), "not UTF-8")):
            self.assertIn(message, run("validate", "--mock", "--golden", path)[0])

    def test_scores_off_the_0_to_1_scale(self):
        # A judge that grades 0..10 would otherwise pass everything.
        for score in (8, -1, "0.9", True, [1], float("nan")):
            bad = self.write("s.jsonl", [score_row(0, score), score_row(1, 0.1)])
            for argv in (("validate", "--scores", bad), ("compare", bad, bad)):
                self.assertIn("from 0 to 1", run(*argv, "--golden", self.golden)[0])

    def test_the_golden_set_cannot_be_used_as_the_score_cache(self):
        before = self.golden.read_bytes()
        code, _ = run("validate", "--mock", "--golden", self.golden, "--out", self.golden)
        self.assertIn("not a score file", code)
        self.assertEqual(self.golden.read_bytes(), before)

    def test_unusual_text_in_the_golden_set(self):
        # A byte-order mark, a line separator JSON allows unescaped, and half an emoji.
        rows = [golden_row(0, True), dict(golden_row(1, False), rationale="a\u2028b\x85c")]
        text = "\ufeff" + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        text += json.dumps(dict(golden_row(2, False), rationale="cut \ud83d")) + "\n"
        golden = self.raw("odd.jsonl", text.encode("utf-8"))
        code, out = run("validate", "--mock", "--golden", golden)
        self.assertEqual(code, 0)
        self.assertIn("golden set         : 3 signal", out)

    def test_empty_rubric_and_impossible_options(self):
        empty = self.raw("rubric.txt", b"\n")
        self.assertIn("is empty", run("validate", "--mock", "--rubric", empty)[0])
        for option in (("--limit", "-1"), ("--threshold", "70"), ("--threshold", "0")):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run("validate", "--mock", *option)[0], 2)


class CacheTests(HarnessCase):
    def setUp(self):
        super().setUp()
        self.golden = self.write("g.jsonl", [golden_row(i, i < 2) for i in range(4)])
        self.out = self.dir / "new" / "scores.jsonl"

    def validate(self, *extra):
        return run("validate", "--golden", self.golden, "--out", self.out, *extra)

    def cached(self):
        return [json.loads(line) for line in self.out.read_text(encoding="utf-8").splitlines()]

    def test_second_run_calls_no_judge(self):
        judge = self.judge(0.9, 0.8, 0.1, 0.2)
        first = self.validate()
        self.assertEqual((first[0], judge.call_count), (0, 4))
        self.assertEqual([r["score"] for r in self.cached()], [0.9, 0.8, 0.1, 0.2])
        second = self.validate()
        self.assertEqual((second[0], judge.call_count), (0, 4))
        self.assertEqual(second[1].split("===", 1)[1], first[1].split("===", 1)[1])

    def test_failed_call_is_not_cached_and_is_retried(self):
        judge = self.judge(0.9, None, 0.1, 0.2, 0.8)
        code, out = self.validate()
        self.assertEqual(code, 1)
        self.assertIn("x-1 run 0: judge error: boom", out)
        self.assertEqual([r["id"] for r in self.cached()], ["x-0", "x-2", "x-3"])
        self.assertEqual(self.validate()[0], 0)
        self.assertEqual(judge.call_count, 5)

    def test_stops_when_the_judge_is_down(self):
        judge = self.judge(None, None, None, None)
        self.assertEqual(self.validate()[0], 2)
        self.assertEqual(judge.call_count, ph.MAX_FAILS_IN_A_ROW)
        self.assertEqual(self.cached(), [])

    def test_passk_reuses_the_validate_run(self):
        judge = self.judge(*[0.9] * 8)
        self.validate()
        code, _ = run("passk", "--k", 2, "--golden", self.golden, "--out", self.out)
        self.assertEqual((code, judge.call_count), (0, 8))
        self.assertEqual(len(self.cached()), 8)

    def test_other_rubric_is_sent_and_kept_out_of_the_old_cache(self):
        judge = self.judge(*[0.9] * 8)
        v2 = HARNESS / "rubrics" / "signal-rationale-v2.txt"
        self.validate()
        self.assertEqual(judge.call_args[0][1], ph.CRITERIA)
        self.assertIn("Use a new --out file", self.validate("--rubric", v2)[0])
        self.assertEqual(judge.call_count, 4)
        run("validate", "--golden", self.golden, "--rubric", v2)
        self.assertEqual(judge.call_args[0][1], v2.read_text(encoding="utf-8"))

    def test_any_judge_text_survives_the_cache(self):
        # Line separators and half an emoji: all legal in a judge's JSON reply.
        for i, summary in enumerate(("a\u2028b", "a\x85b", "cut \ud83d")):
            self.out = self.dir / f"cache{i}.jsonl"
            judge = self.judge(lambda *a, s=summary: {"score": 0.9, "summary": s})
            self.validate()
            self.assertEqual(self.validate()[0], 0)
            self.assertEqual(judge.call_count, 4)
            self.assertEqual({r["summary"] for r in self.cached()}, {summary})

    def test_resume_after_a_missing_final_newline(self):
        self.judge(*[0.9] * 4)
        run("validate", "--golden", self.golden, "--out", self.out, "--limit", 3)
        self.out.write_text(self.out.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
        self.assertEqual(self.validate()[0], 0)
        self.assertEqual(len(self.cached()), 4)

    def test_other_temperature_is_not_mixed_in(self):
        # Reusing runs made at 0 would report the old consistency for the new setting.
        self.judge(*[0.9] * 4)
        with mock.patch.multiple(ph.ceo_report, JUDGE_PROVIDER="openai", JUDGE_TEMPERATURE=0.0):
            self.validate()
        with mock.patch.multiple(ph.ceo_report, JUDGE_PROVIDER="openai", JUDGE_TEMPERATURE=1.0):
            self.assertIn("temperature=0.0", self.validate()[0])

    def test_the_default_model_is_recorded_by_name(self):
        for provider, name in (("openai", ph.ceo_report._OPENAI_DEFAULT),
                               ("anthropic", ph.ceo_report._ANTHROPIC_DEFAULT)):
            with mock.patch.multiple(ph.ceo_report, JUDGE_PROVIDER=provider, JUDGE_MODEL=""):
                self.assertEqual(ph._judge_setup(False)["model"], name)

    def test_cache_without_a_rubric_hash_is_not_extended(self):
        # Appending to it would leave a file with two setups, which no longer loads.
        self.out.parent.mkdir()
        self.out.write_text(json.dumps(score_row(0, 0.9, model="mock", rubric="signal-rationale-v1")) + "\n",
                            encoding="utf-8")
        self.assertIn("Use a new --out file", self.validate("--mock")[0])
        self.assertEqual(len(self.cached()), 1)

    def test_edited_golden_text_is_detected(self):
        self.judge(*[0.9] * 4)
        self.validate()
        rows = [golden_row(i, i < 2) for i in range(4)]
        rows[2]["rationale"] = "rewritten"
        golden = self.write("g2.jsonl", rows)
        self.assertIn("different text", run("validate", "--golden", golden, "--scores", self.out)[0])

    def test_score_file_with_failures_mixes_or_repeats(self):
        ok = [score_row(i, 0.9) for i in range(4)]
        failed = self.write("a.jsonl", ok[:3] + [score_row(3, None)])
        self.assertIn("(1 more have no score)", run("validate", "--golden", self.golden, "--scores", failed)[1])
        mixed = self.write("b.jsonl", ok[:3] + [score_row(3, 0.9, model="other")])
        self.assertIn("more than one judge", run("validate", "--golden", self.golden, "--scores", mixed)[0])
        twice = self.write("c.jsonl", ok + ok[:1])
        self.assertIn("appears twice", run("validate", "--golden", self.golden, "--scores", twice)[0])


class PassKTests(HarnessCase):
    def test_judge_that_always_fails_is_consistent_not_unreliable(self):
        golden = self.write("g.jsonl", [golden_row(i, False) for i in range(3)])
        self.judge(*[0.1] * 6)
        code, out = run("passk", "--k", 2, "--golden", golden)
        self.assertEqual(code, 0)
        self.assertIn("verdict consistency : 100.0%", out)
        self.assertIn("judge pass@1        : 0.0%", out)
        self.assertIn("measures the JUDGE only", out)

    def test_replays_recorded_runs_without_calling_a_judge(self):
        stub = self.judge(0.9)
        scores = HARNESS / "results" / "qwen2.5-7b_synthetic_v1_t0.7_k3.jsonl"
        code, out = run("passk", "--k", 3, "--scores", scores)
        self.assertEqual(code, 0)
        self.assertIn("verdict consistency : 90.0%", out)
        stub.assert_not_called()

    def test_items_without_all_runs_are_counted_out_loud(self):
        golden = self.write("g.jsonl", [golden_row(i, True) for i in range(3)])
        self.judge(0.9, 0.9, 0.9, 0.9, None, 0.9)
        code, out = run("passk", "--k", 2, "--golden", golden)
        self.assertEqual(code, 1)
        self.assertIn("2 x 2 = 4 judge calls (1 item(s) left out, runs missing)", out)

    def test_judge_that_dies_midway_is_not_blamed_on_a_missing_key(self):
        golden = self.write("g.jsonl", [golden_row(i, True) for i in range(3)])
        self.judge(0.9, 0.9, 0.9, None, None, None)
        code, out = run("passk", "--k", 2, "--golden", golden)
        self.assertEqual(code, 2)
        self.assertIn("No item has all 2 runs yet", out)
        self.assertNotIn("ANTHROPIC_API_KEY", out)

    def test_one_run_is_refused(self):
        self.assertIn("at least 2", run("passk", "--mock", "--k", 1)[0])


class CompareTests(HarnessCase):
    def compare(self, a, b, source="human", passing=10):
        """Scores for 20 items or more; the first ten are labeled pass, the rest fail."""
        golden = self.write("g.jsonl", [golden_row(i, i < passing, source) for i in range(max(20, len(a)))])
        fa = self.write("a.jsonl", [score_row(i, s) for i, s in enumerate(a)])
        fb = self.write("b.jsonl", [score_row(i, s) for i, s in enumerate(b)])
        return run("compare", fa, fb, "--golden", golden)

    RIGHT = [0.9] * 10 + [0.1] * 10

    def test_few_disagreements_are_too_small_to_tell(self):
        code, out = self.compare(self.RIGHT, [0.1] * 5 + self.RIGHT[5:])
        self.assertEqual(code, 0)
        self.assertIn("only A matches     : 5", out)
        self.assertIn("too small to tell. Only 5 of 20", out)
        self.assertIn("differ up to 47% of the time", out)  # Wilson upper bound for 5/20

    def test_clear_winner_in_either_order(self):
        worse = [0.1] * 9 + [0.9] + self.RIGHT[10:]  # 9-0 split: p = 2/512
        out = self.compare(self.RIGHT, worse)[1]
        self.assertIn("exact McNemar p    : 0.004", out)
        self.assertIn("A: kappa 1.00", out)
        self.assertIn("B: kappa 0.10", out)  # agree 11/20, chance 0.5 -> 0.05/0.5
        self.assertIn("A matches the labels more often than B", out)
        self.assertIn("B matches the labels more often than A", self.compare(worse, self.RIGHT)[1])

    def test_split_disagreements_are_not_a_winner(self):
        a = [0.1] * 4 + self.RIGHT[4:]
        b = self.RIGHT[:4] + [0.1] * 4 + self.RIGHT[8:]
        self.assertIn("too small to tell. 8 of 20", self.compare(a, b)[1])

    def test_lopsided_labels_can_split_the_two_tests(self):
        # 95 pass, 5 fail. A passes everything: 95 matches, kappa 0. B catches all five
        # bad items but fails 15 good ones: 85 matches, kappa 0.35. McNemar 15-5: p = 0.041.
        always_pass = [0.9] * 100
        strict = [0.1] * 15 + [0.9] * 80 + [0.1] * 5
        out = self.compare(always_pass, strict, passing=95)[1]
        self.assertIn("exact McNemar p    : 0.041", out)
        self.assertIn("Counting matches favors A; kappa, which discounts lucky matches, favors B", out)
        self.assertNotIn("too small", out)

    def test_kappa_interval_alone_does_not_pick_a_winner(self):
        # 6-1 split: p = 2 * (1 + 7) / 128 = 0.125, yet the bootstrap interval excludes 0.
        b = [0.1] * 6 + self.RIGHT[6:]
        a = self.RIGHT[:19] + [0.9]
        out = self.compare(a, b)[1]
        self.assertIn("exact McNemar p    : 0.125", out)
        self.assertIn("add labeled items", out)
        self.assertNotIn("more than chance explains", out)

    def test_large_even_split_is_not_called_too_small(self):
        right = [0.9] * 300 + [0.1] * 300
        a = [0.1] * 5 + right[5:]
        b = right[:5] + [0.1] * 5 + right[10:]
        out = self.compare(a, b, passing=300)[1]
        self.assertIn("No real difference: 10 of 600", out)
        self.assertNotIn("too small", out)

    def test_one_sided_labels_have_no_kappa(self):
        out = self.compare([0.9] * 20, [0.9] * 13 + [0.1] * 7, passing=20)[1]
        self.assertIn("A: kappa n/a", out)
        self.assertIn("every label is the same", out)
        self.assertIn("A matches the labels more often than B", out)  # 7-0 split: p = 2/128

    def test_model_labels_are_called_out(self):
        self.assertIn("another model's labels", self.compare(self.RIGHT, self.RIGHT, "synthetic-model")[1])

    def test_only_shared_items_are_paired(self):
        self.assertIn("15 scored by both (5 left out)", self.compare(self.RIGHT, self.RIGHT[:15])[1])


class MockCliTests(HarnessCase):
    """The commands CI runs."""

    def test_validate_and_passk(self):
        for argv in (("validate", "--mock"), ("passk", "--mock", "--k", "5")):
            code, out = run(*argv)
            self.assertEqual(code, 0)
            self.assertIn("MOCK", out)
            self.assertNotIn("trustworthy", out)


if __name__ == "__main__":
    unittest.main()
