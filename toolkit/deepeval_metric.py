"""
deepeval_metric.py — judge() as a DeepEval custom metric, with a cross-family check.

DeepEval will grade a model's output with the same model if you let it. This metric
asks which model wrote the output, picks a configured judge from a DIFFERENT family
when there is one, and warns when there is not (self-preference bias).

    from deepeval.test_case import LLMTestCase
    from deepeval_metric import CrossFamilyJudge

    metric = CrossFamilyJudge(criteria="Faithful to the source data; no invented numbers",
                              generator="claude-sonnet-4-5")   # what wrote actual_output
    metric.measure(LLMTestCase(input="recap", actual_output=text, context=[source_data]))
    print(metric.score, metric.reason)

Judge credentials are the same env vars ceo_report.py documents. Leave EVAL_JUDGE_PROVIDER
unset to get the choice above: setting it, as .env.example does, pins one provider. DeepEval
is only imported when CrossFamilyJudge is first used:  pip install deepeval  (Python 3.10+)

RIGOR NOTE: a different family removes one bias. It does not make the judge correct;
validate it against labels first (harness/README.md).
"""
import asyncio
import re
import warnings

import ceo_report

# Family = who trained the model, guessed from its name. Checked in order.
_FAMILIES = (
    ("anthropic", r"claude|anthropic"),
    ("google", r"gemini|gemma"),
    ("qwen", r"qwen|qwq"),
    ("meta", r"(?<!o)llama"),          # not "ollama/...", which is a host
    ("mistral", r"mistral|mixtral|ministral|codestral|magistral"),
    ("deepseek", r"deepseek"),
    ("xai", r"grok"),
    ("cohere", r"command-|cohere"),
    ("microsoft", r"\bphi-?\d"),
    # Narrow on purpose: marco-o1 (built on Qwen), gpt-neox and gpt4all are not OpenAI's.
    ("openai", r"openai|chatgpt|gpt-oss|gpt-?\d(?!all)|(?:^|[/:])o[1-9]\b"),
)


def model_family(name):
    """Family for a model name ("qwen2.5:7b" -> "qwen"), or None if unrecognised.

    A guess from the name only. A fine-tune or distillation can hide its parent:
    "deepseek-r1-distill-qwen" counts as qwen because qwen is checked first, but Ollama
    ships the same kind of model as "deepseek-r1:7b", which counts as deepseek.
    """
    for family, pattern in _FAMILIES:
        if re.search(pattern, (name or "").lower()):
            return family
    return None


def available_judges():
    """[(provider, model)] for every provider with credentials, in judge()'s own order."""
    name, pinned = ceo_report.JUDGE_MODEL, ceo_report.JUDGE_PROVIDER
    is_claude = name.startswith("claude")
    judges = []
    # Both providers share EVAL_JUDGE_MODEL, and one name cannot suit two. As in
    # judge(both=True), a Claude name goes to Anthropic and any other name to the endpoint,
    # and the provider left without a name uses its default.
    if ceo_report.ANTHROPIC_KEY and pinned in ("", "anthropic"):
        judges.append(("anthropic", name if is_claude else ceo_report._ANTHROPIC_DEFAULT))
    if ceo_report.JUDGE_URL and ceo_report.JUDGE_KEY and pinned in ("", "openai"):
        taken = is_claude and judges
        judges.append(("openai", ceo_report._OPENAI_DEFAULT if taken or not name else name))
    return judges


def pick_judge(generator):
    """Return (provider, model, cross_family) for grading `generator`'s output.

    cross_family is True, False, or None when either family is unknown. A known
    cross-family judge wins, then an unknown one, then a same-family one.
    """
    gen = model_family(generator)
    options = []
    for provider, model in available_judges():
        fam = model_family(model)
        options.append((provider, model, None if gen is None or fam is None else fam != gen))
    if not options:
        raise RuntimeError("no judge configured: set ANTHROPIC_API_KEY or EVAL_JUDGE_URL/KEY "
                           "(EVAL_JUDGE_PROVIDER must name one that has credentials)")
    return min(options, key=lambda o: {True: 0, None: 1, False: 2}[o[2]])


def _payload(test_case):
    """The output plus its source data. With no ground truth to check against, a judge
    can only assess internal consistency, not faithfulness."""
    source = list(test_case.context or []) + list(test_case.retrieval_context or [])
    parts = [f"INPUT:\n{test_case.input}"]
    if source:
        parts.append("SOURCE DATA (ground truth, verify every figure against this):\n"
                     + "\n".join(str(s) for s in source))
    if test_case.expected_output:
        parts.append(f"REFERENCE ANSWER:\n{test_case.expected_output}")
    parts.append(f"OUTPUT TO GRADE:\n{test_case.actual_output}")
    return "\n\n".join(parts)


def _call_judge(provider, model, output, criteria):
    # judge() picks its provider from the environment and takes no provider argument,
    # so call the per-provider function it would have dispatched to.
    call = {"anthropic": ceo_report._judge_anthropic, "openai": ceo_report._judge_openai}[provider]
    return call(output, criteria, model)


def _build_metric_class():
    try:
        from deepeval.metrics import BaseMetric
    except ImportError as e:
        raise ImportError("CrossFamilyJudge needs DeepEval, which is not installed or failed to "
                          f"import ({e}). Run: pip install deepeval  (Python 3.10+)") from e

    class CrossFamilyJudge(BaseMetric):
        """DeepEval metric backed by ceo_report's judge, on a non-generator family if possible."""

        # evaluate() clones a metric by passing its attributes back to __init__ by name,
        # so every argument here must also be stored under the same name.
        def __init__(self, criteria, generator, threshold=0.7):
            self.criteria = criteria
            self.generator = generator
            self.threshold = threshold
            self.provider, self.evaluation_model, self.cross_family = pick_judge(generator)
            if self.cross_family is False:
                warnings.warn(f"judge {self.evaluation_model!r} is the same family as the generator "
                              f"{generator!r}; scores may be inflated by self-preference. "
                              "Configure a judge from another family.", stacklevel=2)
            elif self.cross_family is None:
                warnings.warn(f"cannot tell whether judge {self.evaluation_model!r} and generator "
                              f"{generator!r} are different families; check by hand.", stacklevel=2)

        def measure(self, test_case, *args, **kwargs):
            self.score, self.reason, self.success = None, None, False
            if not test_case.actual_output:
                raise ValueError("test case has no actual_output to grade")
            ev = _call_judge(self.provider, self.evaluation_model, _payload(test_case), self.criteria)
            if ev["score"] is None:
                # A judge that failed is not an output that scored 0: raise, so DeepEval
                # records an error instead of a fail.
                raise RuntimeError(f"no score from judge: {ev['summary']}")
            tag = {True: "cross-family", False: "SAME FAMILY as generator", None: "family unknown"}
            self.score = ev["score"]
            self.reason = f"{ev['summary']} [judge: {self.evaluation_model}, {tag[self.cross_family]}]"
            self.success = self.score >= self.threshold
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return await asyncio.to_thread(self.measure, test_case)   # judge() blocks on HTTP

        def is_successful(self):
            return bool(self.success)

        @property
        def __name__(self):
            return "Cross-family judge"

    return CrossFamilyJudge


def __getattr__(name):
    # Build the class on first use, so importing this module never needs DeepEval.
    if name == "CrossFamilyJudge":
        cls = globals()[name] = _build_metric_class()
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
