"""
Offline tests for deepeval_metric.py. DeepEval is replaced by a tiny fake, so these
run without it installed, and nothing here touches the network or needs a key.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import asyncio
import json
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ceo_report  # noqa: E402
import deepeval_metric as dm  # noqa: E402

LOCAL_URL = "http://localhost:11434/v1/chat/completions"


def fake_deepeval():
    pkg, metrics = types.ModuleType("deepeval"), types.ModuleType("deepeval.metrics")
    metrics.BaseMetric = type("BaseMetric", (), {})
    pkg.metrics = metrics
    return {"deepeval": pkg, "deepeval.metrics": metrics}


def case(output="NVDA closed at 1142", context=None):
    return types.SimpleNamespace(input="recap", actual_output=output, expected_output=None,
                                 context=context, retrieval_context=None)


class MetricTestCase(unittest.TestCase):
    """Fake DeepEval, no judge configured, and no metric class cached from another test."""

    def setUp(self):
        for patcher in (mock.patch.dict(sys.modules, fake_deepeval()), mock.patch.dict(vars(dm))):
            patcher.start()
            self.addCleanup(patcher.stop)
        vars(dm).pop("CrossFamilyJudge", None)
        self.configure()

    def configure(self, anthropic="", url="", model="", provider=""):
        patcher = mock.patch.multiple(
            ceo_report, ANTHROPIC_KEY=anthropic, JUDGE_URL=url, JUDGE_KEY="k" if url else "",
            JUDGE_MODEL=model, JUDGE_PROVIDER=provider)
        patcher.start()
        self.addCleanup(patcher.stop)

    def metric(self, generator, **kw):
        """Build a metric, returning it with any warning messages."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = dm.CrossFamilyJudge(criteria="be faithful", generator=generator, **kw)
        return m, [str(w.message) for w in caught]


class FamilyTests(unittest.TestCase):
    def test_known_names(self):
        for name, family in [
            ("claude-haiku-4-5-20251001", "anthropic"), ("gpt-4o-mini", "openai"), ("o3-mini", "openai"),
            ("qwen2.5:7b", "qwen"), ("meta-llama/Llama-3.1-8B", "meta"), ("gemini-2.0-flash", "google"),
            ("ollama/mistral", "mistral"), ("phi-4", "microsoft"), ("deepseek-chat", "deepseek"),
        ]:
            self.assertEqual(dm.model_family(name), family, name)

    def test_unknown_is_none(self):
        for name in ("my-finetune", "", None):
            self.assertIsNone(dm.model_family(name))

    def test_lookalike_names_are_unknown_not_openai(self):
        """marco-o1 is built on Qwen. Calling it openai would report a Qwen judge as independent."""
        for name in ("marco-o1", "AIDC-AI/Marco-o1", "gpt-neox-20b", "gpt-j-6b", "gpt4all-13b-snoozy"):
            self.assertIsNone(dm.model_family(name), name)
        for name in ("o1", "openai/o3-mini", "azure:o1", "gpt4", "chatgpt-4o-latest", "gpt-oss:20b"):
            self.assertEqual(dm.model_family(name), "openai", name)


class LazyImportTests(MetricTestCase):
    def test_missing_deepeval_says_how_to_install(self):
        with mock.patch.dict(sys.modules, {"deepeval": None, "deepeval.metrics": None}):
            with self.assertRaisesRegex(ImportError, "pip install deepeval"):
                dm.CrossFamilyJudge

    def test_other_attributes_still_fail_normally(self):
        with self.assertRaises(AttributeError):
            dm.no_such_name


class PickJudgeTests(MetricTestCase):
    def test_nothing_configured_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no judge configured"):
            dm.pick_judge("claude-sonnet-4-5")

    def test_prefers_the_other_family(self):
        self.configure(anthropic="k", url=LOCAL_URL, model="qwen2.5:7b")
        self.assertEqual(dm.pick_judge("claude-sonnet-4-5"), ("openai", "qwen2.5:7b", True))
        provider, model, cross = dm.pick_judge("qwen-max")
        self.assertEqual((provider, cross), ("anthropic", True))
        self.assertEqual(dm.model_family(model), "anthropic")   # not sent the Qwen name

    def test_a_claude_name_is_not_sent_to_the_other_provider(self):
        """judge(both=True) already splits the shared name this way; without it no cross-family judge is found."""
        self.configure(anthropic="k", url="https://api.openai.com/v1/chat/completions", model="claude-sonnet-4-5")
        self.assertEqual(dm.pick_judge("claude-haiku-4-5"), ("openai", ceo_report._OPENAI_DEFAULT, True))
        self.assertEqual(dm.pick_judge("gpt-4o"), ("anthropic", "claude-sonnet-4-5", True))

    def test_a_claude_name_is_kept_when_it_can_only_mean_the_endpoint(self):
        """A router serves Claude under the OpenAI protocol. Swapping the model silently would be worse."""
        for setup in ({"anthropic": ""}, {"anthropic": "k", "provider": "openai"}):
            self.configure(url=LOCAL_URL, model="claude-sonnet-4-5", **setup)
            self.assertEqual(dm.pick_judge("claude-haiku-4-5"), ("openai", "claude-sonnet-4-5", False))

    def test_router_style_name_is_not_sent_to_anthropic(self):
        self.configure(anthropic="k", url=LOCAL_URL, model="anthropic/claude-sonnet-4-5")
        self.assertEqual(dm.available_judges(), [("anthropic", ceo_report._ANTHROPIC_DEFAULT),
                                                 ("openai", "anthropic/claude-sonnet-4-5")])

    def test_known_cross_family_beats_unknown(self):
        self.configure(anthropic="k", url=LOCAL_URL, model="my-finetune")
        self.assertEqual(dm.pick_judge("gpt-4o")[0], "anthropic")

    def test_unknown_beats_same_family(self):
        self.configure(anthropic="k", url=LOCAL_URL, model="my-finetune")
        self.assertEqual(dm.pick_judge("claude-sonnet-4-5"), ("openai", "my-finetune", None))

    def test_explicit_provider_is_respected(self):
        self.configure(anthropic="k", url=LOCAL_URL, model="qwen2.5:7b", provider="anthropic")
        self.assertEqual(dm.pick_judge("claude-sonnet-4-5")[::2], ("anthropic", False))


class MetricTests(MetricTestCase):
    def test_warns_when_judge_and_generator_share_a_family(self):
        self.configure(anthropic="k")
        m, messages = self.metric("claude-sonnet-4-5")
        self.assertIs(m.cross_family, False)
        self.assertEqual(len(messages), 1)
        self.assertIn("same family", messages[0])

    def test_no_warning_when_cross_family(self):
        self.configure(url=LOCAL_URL, model="qwen2.5:7b")
        self.assertEqual(self.metric("claude-sonnet-4-5")[1], [])

    def test_unknown_family_warns_rather_than_claiming_independence(self):
        self.configure(url=LOCAL_URL, model="my-finetune")
        self.assertIn("cannot tell", self.metric("claude-sonnet-4-5")[1][0])

    def test_threshold_decides_success(self):
        self.configure(url=LOCAL_URL, model="qwen2.5:7b")
        m, _ = self.metric("claude-sonnet-4-5", threshold=0.7)
        for score, ok in ((0.7, True), (0.69, False)):
            with mock.patch.object(ceo_report, "_judge_openai", return_value={"score": score, "summary": "s"}):
                self.assertEqual(m.measure(case()), score)
            self.assertIs(m.is_successful(), ok)
        self.assertIn("qwen2.5:7b, cross-family", m.reason)

    def test_async_matches_sync(self):
        self.configure(url=LOCAL_URL, model="qwen2.5:7b")
        m, _ = self.metric("claude-sonnet-4-5")
        with mock.patch.object(ceo_report, "_judge_openai", return_value={"score": 0.9, "summary": "s"}):
            self.assertEqual(asyncio.run(m.a_measure(case())), 0.9)

    def test_judge_failure_raises_and_clears_the_old_score(self):
        self.configure(url=LOCAL_URL, model="qwen2.5:7b")
        m, _ = self.metric("claude-sonnet-4-5")
        m.score, m.success = 0.9, True
        with mock.patch.object(ceo_report, "_judge_openai", return_value={"score": None, "summary": "timeout"}):
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                m.measure(case())
        self.assertIsNone(m.score)
        self.assertFalse(m.is_successful())

    def test_empty_output_raises(self):
        self.configure(url=LOCAL_URL, model="qwen2.5:7b")
        with self.assertRaisesRegex(ValueError, "actual_output"):
            self.metric("claude-sonnet-4-5")[0].measure(case(output=None))

    def test_request_reaches_the_chosen_endpoint_with_source_data(self):
        """Only the socket is faked, so this also catches a change in the ceo_report functions we call."""
        self.configure(anthropic="k", url=LOCAL_URL, model="qwen2.5:7b")
        reply = {"choices": [{"message": {"content": '{"score": 0.2, "summary": "wrong price"}'}}]}
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = json.dumps(reply).encode()
        m, _ = self.metric("claude-sonnet-4-5")
        with mock.patch("urllib.request.urlopen", return_value=resp) as urlopen:
            self.assertEqual(m.measure(case(context=["NVDA closed 1098.00"])), 0.2)
        request = urlopen.call_args[0][0]
        body = json.loads(request.data)
        self.assertEqual((request.full_url, body["model"]), (LOCAL_URL, "qwen2.5:7b"))
        for text in ("be faithful", "SOURCE DATA", "NVDA closed 1098.00", "NVDA closed at 1142"):
            self.assertIn(text, body["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
