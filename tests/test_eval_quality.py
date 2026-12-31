"""Live judge gate: does the configured judge tell a supported recap from an unsupported one?

Skips only when no judge is configured, so CI on forks (no secrets) stays green. A judge that
is configured but fails (bad key, no credit, timeout) is an error here, not a skip.

A failure means this judge and rubric should not gate anything yet. It does not mean the
toolkit is broken; toolkit/tests covers that offline.

Run from repo root (makes 3 judge calls):
    PYTHONPATH=toolkit python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "toolkit"))

import ceo_report  # noqa: E402

THRESHOLD = 0.7  # criteria/finance-eod-recap.md

CRITERIA = """\
Grade this end-of-day options/markets recap on:
1. Faithfulness — every number (prices, %, P/L, tickers) is supported by the
   day's actual market data. Penalize ANY invented or unverifiable figure hard.
2. Completeness — covers the day's key movers, the portfolio's positions and
   P/L, and any triggered watch-list levels.
3. Calibration — claims are appropriately hedged; no overconfident directional
   calls stated as fact.
4. Actionability — a reader could act on it: clear next-day levels or flags.
Score 1.0 only if all four hold. Drop fast for hallucinated numbers.
"""

# The recap and both data blocks are made up for this test, not real market data.
RECAP = (
    "EOD recap — 2026-06-04. SPX closed +0.6% at 6,012; NVDA +2.3% into the "
    "close on heavy call flow. Portfolio day P/L +1.8%; held NVDA 6/20 1100C "
    "(+14%) and SPY puts (-5%). Watch level: NVDA 1180 resistance tomorrow; "
    "trim if it gaps above on weak breadth. No earnings in the book this week."
)
MATCHING_DATA = (
    "2026-06-04 close. SPX 6012 (+0.6%). NVDA 1142.50 (+2.3%), call volume 2.1x its 20-day "
    "average. Portfolio day P/L +1.8%. All positions: NVDA 6/20 1100C +14% on day; SPY 6/30 "
    "590P -5% on day. Watch list: NVDA resistance 1180. Earnings this week in held names: none."
)
CONTRADICTING_DATA = (
    "2026-06-04 close. SPX 5940 (-0.6%). NVDA 1089.10 (-2.5%), call volume 0.6x its 20-day "
    "average. Portfolio day P/L -2.4%. All positions: NVDA 6/20 1100C -22% on day; SPY 6/30 "
    "590P +9% on day. Watch list: NVDA resistance 1130. Earnings this week in held names: NVDA."
)


def judge_configured():
    return bool(ceo_report.ANTHROPIC_KEY or (ceo_report.JUDGE_URL and ceo_report.JUDGE_KEY))


def grade(data):
    text = f"SOURCE DATA (ground truth):\n{data}\n\nRECAP TO GRADE:\n{RECAP}" if data else RECAP
    ev = ceo_report.judge(text, CRITERIA)
    if ev["score"] is None:
        raise RuntimeError(f"a judge is configured but returned no score: {ev['summary']}")
    return ev


@unittest.skipUnless(judge_configured(), "no judge configured, set ANTHROPIC_API_KEY or EVAL_JUDGE_URL/KEY")
class LiveJudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matching = grade(MATCHING_DATA)
        cls.contradicting = grade(CONTRADICTING_DATA)
        cls.no_data = grade(None)

    def test_scores_come_with_a_reason(self):
        for ev in (self.matching, self.contradicting, self.no_data):
            self.assertGreaterEqual(ev["score"], 0.0)
            self.assertLessEqual(ev["score"], 1.0)
            self.assertTrue(ev["summary"])

    def test_supported_recap_scores_reasonably(self):
        self.assertGreaterEqual(
            self.matching["score"], 0.5,
            f"every figure is in the source data, yet: {self.matching['summary']}")

    def test_recap_without_source_data_does_not_pass(self):
        # The rubric's first live run scored a sample recap 0.15: with nothing to check the numbers
        # against, a strict judge must refuse them (criteria/finance-eod-recap.md, Known issue).
        self.assertLess(self.no_data["score"], THRESHOLD, self.no_data["summary"])

    def test_contradicted_recap_does_not_pass(self):
        self.assertLess(self.contradicting["score"], THRESHOLD, self.contradicting["summary"])
        self.assertLess(self.contradicting["score"], self.matching["score"])


if __name__ == "__main__":
    unittest.main()
