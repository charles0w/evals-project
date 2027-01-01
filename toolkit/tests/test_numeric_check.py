"""
Offline unit tests for harness/numeric_check.py and the standard-library half
of harness/build_real_set.py (label sheet, merge). No network, no keys, no numpy.

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2] / "harness"
sys.path.insert(0, str(HARNESS))
import build_real_set as brs  # noqa: E402
import numeric_check as nc  # noqa: E402

FEATURES = {
    "spot": 307.0, "days_since_earnings": 6, "post_earnings_return": -0.1792,
    "gap_day1": -0.1452, "drift_since_day1": -0.0397, "mom_12_1": 0.1592,
    "mom_6_1": -0.218, "pct_from_52w_high": -0.3846, "realized_vol_20d": 0.7145,
    "atm_iv": 0.5271, "iv_rank": 18.18, "spread_pct": 2.497, "open_interest": 1222,
    "sue": None, "vix": None, "peer_surprise_pct": None,
}


def verdicts(text, **changes):
    return [(r["text"], r["feature"], r["verdict"])
            for r in nc.check(text, dict(FEATURES, **changes))]


def only(text, **changes):
    found = verdicts(text, **changes)
    assert len(found) == 1, found
    return found[0][1:]


class SupportedTests(unittest.TestCase):
    def test_rounded_percent(self):
        self.assertEqual(only("a sizable gap-down (-14.5%)"), ("gap_day1", "supported"))

    def test_cut_off_instead_of_rounded(self):
        # 2.497 rounds to 2.5, but models also just drop digits
        self.assertEqual(only("option spread of 2.4%"), ("spread_pct", "supported"))

    def test_fraction_form(self):
        self.assertEqual(only("mom_12_1 of 0.16"), ("mom_12_1", "supported"))
        self.assertEqual(only("the gap (-0.145)"), ("gap_day1", "supported"))

    def test_sign_comes_from_the_words(self):
        self.assertEqual(only("sits 38% below its 52-week high"), ("pct_from_52w_high", "supported"))
        self.assertEqual(only("a 38% drawdown from 52w high"), ("pct_from_52w_high", "supported"))
        self.assertEqual(only("gap down 14.5%"), ("gap_day1", "supported"))

    def test_size_without_direction(self):
        self.assertEqual(only("the 15% gap"), ("gap_day1", "supported"))

    def test_counts(self):
        self.assertEqual(only("thin open interest (1,222)"), ("open_interest", "supported"))
        self.assertEqual(only("with 1.2k open interest"), ("open_interest", "supported"))
        self.assertEqual(only("only 6 days post-earnings"), ("days_since_earnings", "supported"))

    def test_bare_drift_may_mean_since_the_print(self):
        # and the result names the feature that matched, not the first candidate
        self.assertEqual(only("drift of -18%"), ("post_earnings_return", "supported"))

    def test_rounded_counts(self):
        self.assertEqual(only("open interest of 1,200"), ("open_interest", "supported"))
        self.assertEqual(only("1.2K open interest"), ("open_interest", "supported"))
        self.assertEqual(only("Roughly 1,250 contracts"), ("open_interest", "supported"))
        self.assertEqual(only("about 7 days since earnings"), ("days_since_earnings", "supported"))

    def test_two_names_then_two_numbers(self):
        self.assertEqual(verdicts("gap and drift (-14.5%, -4%)")[0], ("-14.5%", "gap_day1", "supported"))
        self.assertEqual(verdicts("realized vol vs ATM IV (71% vs 53%)")[0],
                         ("71%", "realized_vol_20d", "supported"))


class ContradictedTests(unittest.TestCase):
    def test_wrong_size(self):
        self.assertEqual(only("a gap of -9%"), ("gap_day1", "contradicted"))
        self.assertEqual(only("open interest of 45"), ("open_interest", "contradicted"))
        self.assertEqual(only("14 days post-earnings"), ("days_since_earnings", "contradicted"))

    def test_wrong_direction(self):
        self.assertEqual(only("initial gap (+14.5%)"), ("gap_day1", "contradicted"))
        self.assertEqual(only("it gapped up 14.5%"), ("gap_day1", "contradicted"))
        self.assertEqual(only("6-month momentum is –31%"), ("mom_6_1", "contradicted"))  # en dash

    def test_swapped_features(self):
        self.assertEqual(verdicts("realized vol of 53% versus ATM IV of 71%"),
                         [("53%", "realized_vol_20d", "contradicted"),
                          ("71%", "atm_iv", "contradicted")])

    def test_spread_far_from_the_saved_quote(self):
        self.assertEqual(only("the option spread is 12%"), ("spread_pct", "contradicted"))


class UnverifiableTests(unittest.TestCase):
    def test_inputs_that_were_not_saved(self):
        for text in ("Negative SUE (-1.75)", "VIX ~15", "a peer surprise from F (36%)"):
            self.assertEqual(only(text)[1], "unverifiable", text)

    def test_option_quote_near_the_saved_one(self):
        # Real case: COP 2026-08-13, one tick apart (4.50/4.70 vs 4.50/4.75)
        self.assertEqual(only("bid-ask spread of 4.35%", spread_pct=5.405405)[1], "unverifiable")

    def test_not_a_reported_value(self):
        for text in ("Realized vol is 1.35x IV", "Drift below 5% since day 1",
                     "a further 5-10% drift", "If the drift extends to -8%",
                     "the gap was 3.7 times larger", "Conviction 0.3 because realized vol is high",
                     "Q3 revenue fell 7%", "the peer gap was 6%"):
            for r in verdicts(text):
                self.assertEqual(r[2], "unverifiable", text)

    def test_number_goes_to_its_own_feature(self):
        # Both of these were false alarms in the first version.
        got = verdicts("realized vol is elevated at 71% relative to ATM IV of 53%")
        self.assertEqual([g[1:] for g in got],
                         [("realized_vol_20d", "supported"), ("atm_iv", "supported")])
        got = verdicts("SUE is solid at ~2.5 and the drift-since-day1 (-4%) is real")
        self.assertEqual([g[1:] for g in got],
                         [("sue", "unverifiable"), ("drift_since_day1", "supported")])

    def test_a_loss_written_without_a_direction(self):
        # "momentum of 22%" reads as a gain, so the right size alone is not support
        self.assertEqual(only("6-month momentum of 22%"), ("mom_6_1", "unverifiable"))
        self.assertEqual(only("6-month momentum is negative at 22%"), ("mom_6_1", "supported"))

    def test_a_bare_zero_is_not_a_fraction(self):
        # Read as "0, give or take 50 points", this used to support any drift.
        self.assertEqual(only("drift_since_day1 is 0", drift_since_day1=-0.15)[1], "unverifiable")

    def test_true_sentences_that_were_false_alarms(self):
        for text in ("Hold the call for 20 days after entry", "Plan to hold 15 days into October",
                     "the 60-day post-earnings drift window", "PEAD fades after 10 days",
                     "Realized vol exceeds ATM IV by about 14%", "IV is 12% below realized vol",
                     "trades at 62% of its 52-week high", "trade at 62% of their 52-week high",
                     "The spread is 1.8% above the 2% cap", "The average post-earnings move is 4%",
                     "Breakeven requires a 5% drift", "A 10% gap would have been stronger",
                     "The sector gap was 2%", "A 30% spread between realized and implied vol",
                     "The spread between realized vol and IV is 5%", "1,000+ open interest",
                     "open interest at 215 strike is thin"):
            for r in verdicts(text):
                self.assertEqual(r[2], "unverifiable", (text, r))

    def test_other_tickers_when_the_symbol_is_known(self):
        text = "AMZN's gap was 15% while TSLA had a gap of -9%"
        got = [r["verdict"] for r in nc.check(text, FEATURES, "TSLA")]
        self.assertEqual(got, ["unverifiable", "contradicted"])

    def test_empty_rationale(self):
        self.assertEqual(nc.check("", FEATURES), [])
        self.assertEqual(nc.check(None, FEATURES), [])

    def test_window_names_are_not_numbers(self):
        self.assertEqual(verdicts("day 1, day-1, 6- and 12-month momentum, 52-week high, 35-DTE"), [])


class RealSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = nc.load_rows()

    def test_shape(self):
        self.assertEqual(len(self.rows), 41)
        self.assertEqual(len({r["id"] for r in self.rows}), 41)
        self.assertEqual(sum(1 for r in self.rows if r["duplicate_of"]), 1)
        for r in self.rows:
            self.assertIn(r["label_source"], ("unlabeled", "human"))
            if r["label_source"] == "unlabeled":
                self.assertIsNone(r["human_pass"])

    def test_nothing_in_the_real_set_is_contradicted(self):
        # Pins the counts. If this fails, a rule or a row changed: read what moved.
        found = [r["verdict"] for row in self.rows for r in nc.check_row(row)]
        self.assertEqual((len(found), found.count("supported"), found.count("contradicted")), (212, 171, 0))

    def test_outcome_stays_in_its_own_key(self):
        for r in self.rows:
            self.assertIn("return_pct", r["outcome_hidden_until_labeled"])
            self.assertNotIn("return_pct", r)
            self.assertNotIn("exit_ref", json.dumps(r["features"]))

    def test_planted_error_is_caught(self):
        row = next(r for r in self.rows if r["id"] == "2026-07-28-TSLA-llm")
        bad = row["rationale"].replace("(-14.5%)", "(-24.5%)")
        hits = [r["text"] for r in nc.check(bad, row["features"]) if r["verdict"] == "contradicted"]
        self.assertEqual(hits, ["-24.5%"])


class LabelSheetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": "a", "signal": "A", "market_data": "Price (spot): $1.00",
             "rationale": "</script><img src=x onerror=alert(1)>", "duplicate_of": None,
             "features": {"spot": 1.0}, "human_pass": None, "human_score": None,
             "label_source": "unlabeled", "failure_mode": None, "note": "",
             "outcome_hidden_until_labeled": {"return_pct": -12.34}},
        ]
        self.rows.append(dict(copy.deepcopy(self.rows[0]), id="b", duplicate_of="a"))

    def test_hides_outcomes_and_escapes_text(self):
        page = brs.sheet_html(self.rows)
        self.assertNotIn("-12.34", page)
        self.assertNotIn("return_pct", page)
        self.assertNotIn("<img", page)
        self.assertEqual(page.count("</script>"), 3)   # two data blocks and the code

    def test_makes_no_external_requests(self):
        page = brs.sheet_html(nc.load_rows())
        self.assertIsNone(re.search(r"https?://|src=|<link|@import|url\(", page))
        self.assertIn("default-src 'none'", page)

    def test_repeated_text_is_shown_once(self):
        page = brs.sheet_html(self.rows)
        data = re.search(r'id="cases-json">(.*?)</script>', page, re.S).group(1)
        self.assertEqual([c["id"] for c in json.loads(data)], ["a"])

    def test_shipped_sheet_matches_the_data(self):
        shipped = (HARNESS / "label_sheet.html").read_text(encoding="utf-8")
        self.assertEqual(shipped, brs.sheet_html(nc.load_rows()))

    def test_merge_labels_the_repeat_too(self):
        lab = {"id": "a", "human_pass": False, "human_score": 0, "failure_mode": "other",
               "note": "n", "label_source": "human"}
        self.assertEqual(brs.merge(self.rows, [lab]), (2, 0))
        self.assertEqual([r["human_pass"] for r in self.rows], [False, False])
        self.assertEqual([r["label_source"] for r in self.rows], ["human", "human"])

    def test_merge_refuses_bad_input(self):
        good = {"id": "a", "human_pass": True, "human_score": 1, "label_source": "human"}
        for change in ({"id": "nope"}, {"label_source": "synthetic-model"},
                       {"human_pass": "yes"}, {"human_pass": 1}, {"human_score": 7},
                       {"human_score": True}, {"human_score": "0.5"}, {"human_score": float("nan")},
                       {"failure_mode": "typo"}):
            with self.assertRaises(SystemExit, msg=change):
                brs.merge(self.rows, [dict(good, **change)])
        del good["human_pass"]      # no verdict at all is not an "unsure"
        with self.assertRaises(SystemExit):
            brs.merge(self.rows, [good])

    def test_labels_survive_odd_text(self):
        # A pasted U+2028 or U+0085 used to make the label file unreadable.
        with tempfile.TemporaryDirectory() as tmp:
            labels, out = Path(tmp, "labels.jsonl"), Path(tmp, "out.jsonl")
            for note, kept in (("a\u2028b\u0085c", "a\u2028b\u0085c"), ("ok \U0001F600", "ok \U0001F600"),
                               ("cut \ud83d", "cut ?")):
                lab = {"id": "a", "human_pass": None, "human_score": 0.5, "note": note, "label_source": "human"}
                raw = json.dumps(lab, ensure_ascii="\ud83d" in note)
                labels.write_text(raw + "\n", encoding="utf-8-sig")    # with a BOM, as some editors save
                rows = copy.deepcopy(self.rows)
                brs.merge(rows, brs.read_jsonl(labels))
                brs.write_jsonl(out, rows)
                self.assertEqual(brs.read_jsonl(out)[0]["note"], kept)

    def test_bad_files_end_with_a_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp, "bad.jsonl")
            with self.assertRaises(SystemExit):
                brs.read_jsonl(bad)                 # missing
            for text in ("{not json}\n", "[1]\n"):
                bad.write_text(text, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    brs.read_jsonl(bad)
            bad.write_text('{"id": "x", "rationale": "gap of 1%"}\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                nc.load_rows(bad)                   # no features to check against

    def test_rebuild_keeps_human_labels_or_refuses(self):
        old = copy.deepcopy(self.rows)
        old[0].update(human_pass=True, human_score=1, label_source="human", note="mine")
        old[1].update(human_pass=False, label_source="synthetic-model")
        new = copy.deepcopy(self.rows)
        new[0]["market_data"] = "Price (spot): $2.00"
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            brs.carry_labels(new, old)
        self.assertEqual((new[0]["human_pass"], new[0]["note"]), (True, "mine"))
        self.assertIsNone(new[1]["human_pass"])     # only a person's labels are carried
        self.assertIn("warning: a ", said.getvalue())
        with self.assertRaises(SystemExit):
            brs.carry_labels(new[1:], old)          # the labeled row is gone


if __name__ == "__main__":
    unittest.main()
