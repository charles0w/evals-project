#!/usr/bin/env python3
"""
proof_harness.py — the Week-4 PROOF harness (learning-path.md).

Takes ONE bot behavior (ai-trading-bot's signal rationale), runs an LLM judge
over a labeled golden set, and then does the part almost everyone skips: check
the JUDGE against the labels before trusting a single score.

    python proof_harness.py validate              # judge vs the golden labels
    python proof_harness.py passk --k 5           # does the judge repeat itself?
    python proof_harness.py compare A.jsonl B.jsonl   # two judges or two rubrics

WHO WROTE THE LABELS MATTERS. Every golden row carries a label_source:
    human            a person graded it
    synthetic-model  an AI model graded it (all 30 shipped rows: Claude wrote
                     both the rationales and the labels)
    unlabeled        no label yet; skipped wherever a label is needed
Only human labels can show that a judge is right. Against model labels the
harness reports agreement between two models, and the verdict says so. The
human_score / human_pass field names predate label_source and do not mean a
person set them.

Provider: reuses toolkit/ceo_report.judge() — set ANTHROPIC_API_KEY or
EVAL_JUDGE_URL/KEY (see .env.example). Judge with a DIFFERENT model family than
the one that wrote the rationales (self-preference bias).

--out FILE caches each score as it arrives, so an interrupted run resumes.
validate --scores FILE redoes the statistics from such a file without a judge.
--mock is a deterministic offline pseudo-judge: it exercises the pipeline and
the math, and says nothing about any real judge.

Swap in real data with --golden: same fields, your own signals and labels. That
labeled set — not this code — is the durable asset.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "toolkit"))
sys.path.insert(0, str(_HERE))
import ceo_report  # noqa: E402  (the toolkit's provider-aware judge)
import proof_stats as st  # noqa: E402

GOLDEN = _HERE / "golden_signals.jsonl"
DEFAULT_RUBRIC = _HERE / "rubrics" / "signal-rationale-v1.txt"
DEFAULT_THRESHOLD = 0.7  # from criteria/finance-eod-recap.md
MAX_FAILS_IN_A_ROW = 3   # then assume the judge is down, not the item odd
MIN_LABELS = 30          # same bar as validate_judge() in toolkit/ceo_report.py
MIN_FAILS = 10          # of which labeled fail; zero misses in 1 or 2 fails proves nothing
CLOSE_KAPPA = 0.1        # a kappa gap smaller than this is not worth choosing over

# The default rubric's text. Adapted from criteria/finance-eod-recap.md, plus the
# SOURCE DATA check: a judge can only verify numbers it is given.
CRITERIA = DEFAULT_RUBRIC.read_text(encoding="utf-8")


# ---------- golden set ----------

def load_golden(path=GOLDEN):
    items, seen = [], set()
    for num, row in _read_jsonl(path):
        gone = [f for f in ("signal", "market_data", "rationale") if f not in row]
        if gone:
            raise SystemExit(f"{path} line {num}: missing {', '.join(gone)}.")
        # Scores are matched by id, and bool("false") is True: catch both here.
        if row["id"] in seen:
            raise SystemExit(f"{path} line {num}: id {row['id']} appears twice.")
        if row.get("human_pass") not in (True, False, None):
            raise SystemExit(f"{path} line {num}: human_pass must be true, false or null.")
        if row.get("human_score") is not None and not _is_unit(row["human_score"]):
            raise SystemExit(f"{path} line {num}: human_score must be a number from 0 to 1, or null.")
        seen.add(row["id"])
        items.append(row)
    return items


def _is_unit(x):
    """A real number from 0 to 1. Rejects true/false, text and NaN."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8-sig")  # -sig: some editors add a BOM
    except OSError as e:
        raise SystemExit(f"cannot read {path}: {e.strerror}")
    except UnicodeDecodeError:
        raise SystemExit(f"cannot read {path}: it is not UTF-8 text")


def _read_jsonl(path):
    rows = []
    # Not splitlines(): it also breaks on U+2028 and U+0085, which JSON allows inside text.
    for num, line in enumerate(_read_text(path).split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path} line {num} is not valid JSON: {e}")
        if not isinstance(row, dict) or "id" not in row:
            raise SystemExit(f"{path} line {num} is not a JSON object with an id.")
        rows.append((num, row))
    return rows


def label_source(item):
    """Who set this row's label. Missing provenance is never assumed human."""
    return item.get("label_source") or "unknown"


def _is_labeled(item):
    return label_source(item) != "unlabeled" and item.get("human_pass") is not None


def _label_text(item):
    """The label for display. A person may give only pass/fail, with no 0..1 score."""
    if not _is_labeled(item):
        return "none"
    if item.get("human_score") is None:
        return "pass" if item["human_pass"] else "fail"
    return f"{item['human_score']:.2f}"


def _drop_repeats(items):
    """A row marked duplicate_of repeats another row's text; counting it twice inflates n."""
    kept = [it for it in items if not it.get("duplicate_of")]
    if len(kept) < len(items):
        print(f"Leaving out {len(items) - len(kept)} repeated row(s).")
    return kept


def _labeled_items(args):
    """Golden rows that carry a label; says how many were left out."""
    items = load_golden(args.golden)
    if args.limit:
        items = items[: args.limit]
    items = _drop_repeats(items)
    labeled = [it for it in items if _is_labeled(it)]
    if len(labeled) < len(items):
        print(f"Skipping {len(items) - len(labeled)} unlabeled row(s): nothing to compare against.")
    if not labeled:
        raise SystemExit(f"{args.golden} has no labeled rows, so agreement cannot be measured.")
    return labeled


def _source_summary(items):
    counts = Counter(label_source(it) for it in items)
    text = ", ".join(f"{name} {n}/{len(items)}" for name, n in counts.most_common())
    return text if _all_human(items) else text + "  (NOT human labels)"


def _all_human(items):
    return all(label_source(it) == "human" for it in items)


# ---------- judging and the score cache ----------

def _payload(item):
    """The text handed to the judge: the rationale plus its ground-truth data.
    Labels and their source stay out of it."""
    return (
        f"SIGNAL: {item['signal']}\n\n"
        f"SOURCE DATA (ground truth — verify every figure against this):\n"
        f"{item['market_data']}\n\n"
        f"RATIONALE TO GRADE:\n{item['rationale']}"
    )


def _mock_score(item, run_idx=0):
    """Deterministic stand-in judge: centers on the label with seeded noise, so
    borderline items realistically flip across runs. Demo only."""
    h = int(hashlib.sha256(f"{item['id']}:{run_idx}".encode()).hexdigest(), 16)
    noise = ((h % 1000) / 1000.0 - 0.5) * 0.30  # +/- 0.15
    center = item.get("human_score")
    return max(0.0, min(1.0, (0.5 if center is None else center) + noise))


def score_item(item, *, mock, run_idx=0, criteria=CRITERIA):
    """Return {"score": 0..1 or None, "summary": str} for one item."""
    if mock:
        return {"score": _mock_score(item, run_idx), "summary": "mock"}
    return ceo_report.judge(_payload(item), criteria)


def _sha(text):
    # surrogatepass: text cut off mid-emoji holds half a character, which plain UTF-8 rejects
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def _judge_setup(mock):
    """What must stay the same for scores to be comparable. Temperature is None where
    the toolkit does not send one (the mock, and Anthropic's API default)."""
    if mock:
        return {"model": "mock", "temperature": None}
    provider = ceo_report.JUDGE_PROVIDER or ("anthropic" if ceo_report.ANTHROPIC_KEY else "openai")
    if provider == "anthropic":
        return {"model": ceo_report.JUDGE_MODEL or ceo_report._ANTHROPIC_DEFAULT, "temperature": None}
    return {"model": ceo_report.JUDGE_MODEL or ceo_report._OPENAI_DEFAULT,
            "temperature": ceo_report.JUDGE_TEMPERATURE}


def load_scores(path, items=()):
    """Read a score file as {(id, run): row}.

    Rows with no score are failed calls and are ignored, so they get retried.
    Refuses a file that mixes judge settings or rubrics, repeats an id+run, holds a
    score outside 0..1, or was scored on different text than `items` holds: each
    would give a plausible, wrong kappa.
    """
    golden_sha = {it["id"]: _sha(_payload(it)) for it in items}
    rows, setups = {}, set()
    for num, row in _read_jsonl(path):
        if "score" not in row:
            raise SystemExit(f"{path} line {num} has no score field, so this is not a score file.")
        if row["score"] is None:
            continue
        if not _is_unit(row["score"]):
            raise SystemExit(f"{path} line {num}: score must be a number from 0 to 1.")
        key = (row["id"], row.get("run", 0))
        if key in rows:
            raise SystemExit(f"{path} line {num}: {key[0]} run {key[1]} appears twice.")
        want = golden_sha.get(row["id"])
        if want and row.get("item_sha", want) != want:
            raise SystemExit(f"{path} line {num}: {row['id']} was scored on different text "
                             "than the golden set now holds. Re-judge into a new file.")
        rows[key] = row
        setups.add(tuple(row.get(f) for f in ("model", "temperature", "rubric", "rubric_sha")))
    if len(setups) > 1:
        raise SystemExit(f"{path} mixes scores from more than one judge, temperature or rubric.")
    return rows


def _describe(rows):
    """One line on who scored a loaded file (load_scores ensures there is one setup)."""
    row = next(iter(rows.values()), {})
    text = f"{row.get('model') or 'unknown model'}, rubric {row.get('rubric') or 'unknown'}"
    return text if row.get("temperature") is None else f"{text}, temperature {row['temperature']:g}"


def collect_scores(items, runs, args):
    """Judge every item `runs` times. Returns ({(id, run): row}, [failure text]).

    With --out, finished rows are reused and new ones are appended one by one.
    Failures are reported but never written, so the next run tries them again.
    """
    rubric = Path(args.rubric or DEFAULT_RUBRIC)
    criteria = _read_text(rubric)
    if not criteria.strip():
        raise SystemExit(f"rubric {rubric} is empty.")
    stamp = dict(_judge_setup(args.mock), rubric=rubric.stem, rubric_sha=_sha(criteria))

    rows, unfinished = {}, False
    if args.out and Path(args.out).exists():
        rows = load_scores(args.out, items)
        cached = next(iter(rows.values()), stamp)
        for field, now in stamp.items():
            # A missing field counts as different: appending to it would mix two setups.
            if cached.get(field) != now:
                raise SystemExit(f"{args.out} holds scores with {field}={cached.get(field)}, but this "
                                 f"run uses {now}. Use a new --out file.")
        print(f"Reusing {len(rows)} cached score(s) from {args.out}")
        text = _read_text(args.out)
        unfinished = bool(text) and not text.endswith("\n")

    failures, in_a_row = [], 0
    out = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out = open(args.out, "a", encoding="utf-8")
        if unfinished:  # else the next row would join the last line
            out.write("\n")
    try:
        for run in range(runs):
            for it in items:
                if (it["id"], run) in rows:
                    continue
                ev = score_item(it, mock=args.mock, run_idx=run, criteria=criteria)
                if ev["score"] is None:
                    failures.append(f"{it['id']} run {run}: {ev['summary']}")
                    in_a_row += 1
                    if in_a_row >= MAX_FAILS_IN_A_ROW:
                        failures.append(f"stopped after {in_a_row} failures in a row")
                        return rows, failures
                    continue
                in_a_row = 0
                row = {"id": it["id"], "run": run, "score": ev["score"], "summary": ev["summary"]}
                row.update(stamp, item_sha=_sha(_payload(it)))
                rows[(it["id"], run)] = row
                if out:
                    # Escaped to ASCII: a judge can emit half an emoji, which cannot be written.
                    out.write(json.dumps(row) + "\n")
                    out.flush()
    finally:
        if out:
            out.close()
    return rows, failures


def _report_failures(failures):
    if failures:
        print("Some judge calls failed and are left out of the numbers below:")
        for f in failures:
            print(f"  {f}")


def _nothing_scored():
    print("No scores to work with. Set ANTHROPIC_API_KEY or EVAL_JUDGE_URL/KEY, "
          "or pass --mock for an offline demo.")
    return 2


def _bar(frac, width=24):
    fill = int(round(frac * width))
    return "#" * fill + "-" * (width - fill)


# ---------- validate ----------

def cmd_validate(args):
    if args.scores and (args.mock or args.out or args.rubric):
        raise SystemExit("--scores reads finished scores, so it cannot be combined with "
                         "--mock, --out or --rubric.")
    items = _labeled_items(args)
    thr = args.threshold

    if args.scores:
        rows, failures = load_scores(args.scores, items), []
    else:
        rows, failures = collect_scores(items, 1, args)
    _report_failures(failures)

    # One verdict per item: run 0, even if the file also holds repeats for pass^k.
    scored = [it for it in items if (it["id"], 0) in rows]
    if not scored:
        if args.scores:
            raise SystemExit(f"{args.scores} has no run-0 score for any labeled row in {args.golden}.")
        return _nothing_scored()
    missing = len(items) - len(scored)
    judge_raw = [float(rows[(it["id"], 0)]["score"]) for it in scored]
    label_pass = [bool(it["human_pass"]) for it in scored]
    judge_pass = [s >= thr for s in judge_raw]
    mock = _judge_is_mock(rows)

    n = len(scored)
    agree = st.agreement_rate(label_pass, judge_pass)
    kappa = _kappa(label_pass, judge_pass)
    conf = st.confusion(label_pass, judge_pass)
    lo, hi = st.wilson_interval(conf["tp"] + conf["tn"], n)
    with_score = [(it["human_score"], s) for it, s in zip(scored, judge_raw)
                  if it.get("human_score") is not None]
    corr = st.pearson([h for h, _ in with_score], [s for _, s in with_score])
    bad = conf["fp"] + conf["tn"]
    _, fp_hi = st.wilson_interval(conf["fp"], bad)

    print(f"\n=== JUDGE VS LABELS{' (MOCK — illustrative only)' if mock else ''} ===")
    print(f"golden set         : {n} signal rationales" + (f" ({missing} more have no score)" if missing else ""))
    print(f"label source       : {_source_summary(scored)}")
    print(f"judge              : {_describe(rows)}")
    print(f"pass threshold     : {thr}")
    print(f"label pass rate    : {sum(label_pass)}/{n}")
    print(f"judge pass rate    : {sum(judge_pass)}/{n}")
    print("-" * 52)
    print(f"agreement          : {agree:.1%}  [{_bar(agree)}]")
    print(f"  95% CI (Wilson)  : [{lo:.1%}, {hi:.1%}]")
    print(f"Cohen's kappa      : {_kappa_text(kappa)}  ({_kappa_label(kappa)})")
    print(f"score correlation  : {corr:.2f}  (Pearson, raw 0..1, {len(with_score)} items)")
    print(f"confusion (pass=+) : tp={conf['tp']} tn={conf['tn']} "
          f"fp={conf['fp']} fn={conf['fn']}")
    print(f"  precision/recall : {conf['precision']:.2f} / {conf['recall']:.2f}")
    print("-" * 52)
    # The dangerous error for a trading bot: judge waves through a bad signal.
    print(f"FALSE PASSES (judge OK'd a signal labeled fail): {conf['fp']} of {bad}")
    if bad:
        print(f"  with {bad} failing items, the true rate could still be as high as {fp_hi:.0%}")
    misses = [(it, s) for it, s, h, j in zip(scored, judge_raw, label_pass, judge_pass) if h != j]
    if misses:
        print("\nDisagreements for a person to check (criteria drift lives here):")
        for it, s in misses:
            kind = "false-fail" if it["human_pass"] else "FALSE-PASS"
            print(f"  [{kind}] {it['id']}  judge={s:.2f} label={_label_text(it)}"
                  f"  ({it.get('failure_mode', '')})")

    print("\nVERDICT:", _verdict(kappa, conf, mock, human=_all_human(scored), missing=missing))
    return 1 if failures else 0


def _judge_is_mock(rows):
    return any(r.get("model") == "mock" for r in rows.values())


def _kappa(labels, judged):
    """Kappa, or None when every label is the same: it is then 0 or 1 by construction."""
    return st.cohen_kappa(labels, judged) if len(set(labels)) > 1 else None


def _kappa_text(k):
    return "n/a" if k is None else f"{k:.2f}"


def _kappa_label(k):
    if k is None:
        return "undefined, every label is the same"
    if k >= 0.8:
        return "almost perfect"
    if k >= 0.6:
        return "substantial"
    if k >= 0.4:
        return "moderate"
    if k >= 0.2:
        return "fair"
    return "poor"


def _verdict(kappa, conf, mock, human, missing=0):
    if mock:
        return ("MOCK run — this validates the harness math, not a real judge. "
                "Re-run with a real key (different model family) to learn anything about one.")
    if not human:
        return (f"This measured agreement between two models (kappa {_kappa_text(kappa)}, {conf['fp']} "
                "false-pass(es)), because the labels are not all human. It cannot show that the "
                "judge is right: both models may share the same mistakes. Have a person label "
                "rows (label_source: human) before gating anything on this judge.")
    if missing:
        return f"Incomplete — {missing} labeled item(s) have no score. Finish the run before deciding."
    if conf["fp"] > 0:
        return (f"NOT yet trustworthy — {conf['fp']} false-pass(es): the judge waved "
                "through signals you failed. Tighten the rubric and re-validate.")
    if conf["tn"] == 0:
        return "Cannot tell — no item is labeled fail, so the judge was never tested on a bad signal."
    if kappa is None:
        return ("Cannot tell — every item is labeled fail, so a judge that rejects everything "
                "would look just as good.")
    n = sum(conf[c] for c in ("tp", "tn", "fp", "fn"))
    if n < MIN_LABELS:
        return (f"Too few items to decide — {n} labeled, and {MIN_LABELS} are needed. "
                "A judge can look perfect on a handful by luck.")
    if conf["tn"] < MIN_FAILS:
        return (f"Too few failing items to decide — {conf['tn']} labeled fail, and {MIN_FAILS} are "
                "needed. Catching bad output is the whole job, so it has to be tested on some.")
    if kappa >= 0.6:
        return (f"Judge is trustworthy for gating (kappa {kappa:.2f}, no false-passes in "
                f"{conf['tn']} failing items) on rationales like these.")
    return ("Borderline — kappa below 0.6. Sharpen the criteria on the "
            "disagreements above, re-label if your notion of 'good' drifted, re-run.")


# ---------- passk ----------

def cmd_passk(args):
    if args.k < 2:
        raise SystemExit("--k must be at least 2: one run cannot disagree with itself.")
    if args.scores and (args.mock or args.out or args.rubric):
        raise SystemExit("--scores replays recorded runs, so it cannot be combined with --mock, --out or --rubric.")
    items = load_golden(args.golden)
    if args.limit:
        items = items[: args.limit]
    items = _drop_repeats(items)
    thr, k = args.threshold, args.k

    if args.scores:
        rows, failures = load_scores(args.scores, items), []
    else:
        rows, failures = collect_scores(items, k, args)
    _report_failures(failures)
    # An item with a failed run has no complete k-run record, so leave it out.
    done = [it for it in items if all((it["id"], r) in rows for r in range(k))]
    if not done:
        if rows:
            print(f"No item has all {k} runs yet, so consistency cannot be measured.")
            return 2
        return _nothing_scored()
    per_item = [[rows[(it["id"], r)]["score"] >= thr for r in range(k)] for it in done]
    flaky = [(it, runs) for it, runs in zip(done, per_item) if len(set(runs)) > 1]

    res = st.passk(per_item)
    n = res["n_items"]
    lo, hi = st.wilson_interval(n - len(flaky), n)

    print(f"\n=== JUDGE CONSISTENCY ON IDENTICAL INPUTS{' (MOCK — illustrative only)' if args.mock else ''} ===")
    print(f"judge               : {_describe(rows)}")
    print(f"items x runs        : {n} x {k} = {n * k} judge calls"
          + (f" ({len(items) - n} item(s) left out, runs missing)" if n < len(items) else ""))
    print(f"verdict consistency : {res['consistency']:.1%}  [{_bar(res['consistency'])}]")
    print(f"                      share of items where all {k} runs gave the same verdict")
    print(f"  95% CI (Wilson)   : [{lo:.1%}, {hi:.1%}]")
    print(f"judge pass@1        : {res['pass_hat_1']:.1%}  (share of single runs the judge passed)")
    print(f"judge pass^{k}        : {res['pass_k']:.1%}  (share of items the judge passed every time)")
    print("  Both pass rates fall when the set holds bad rationales, which SHOULD fail.")
    print("  Read them as a description of the set, not as reliability.")
    if flaky:
        print(f"\nItems whose verdict flipped ({len(flaky)}/{n}):")
        for it, runs in flaky:
            seq = "".join("P" if x else "." for x in runs)
            print(f"  {it['id']}  [{seq}]  label={_label_text(it)}")
    print("\nNOTE: the rationales are fixed text, so this measures the JUDGE only. It says "
          "nothing\nabout how reliably the trading pipeline writes good rationales. For that, run "
          "the\npipeline k times per input and judge each output. A judge at temperature 0 "
          "repeats\nitself almost by construction, so high consistency there is weak evidence.")
    return 1 if failures else 0


# ---------- compare ----------

def cmd_compare(args):
    items = _labeled_items(args)
    rows_a, rows_b = load_scores(args.a, items), load_scores(args.b, items)
    both = [it for it in items if (it["id"], 0) in rows_a and (it["id"], 0) in rows_b]
    if not both:
        raise SystemExit("No labeled item was scored in both files, so there is nothing to pair.")

    labels = [bool(it["human_pass"]) for it in both]
    a = [rows_a[(it["id"], 0)]["score"] >= args.threshold for it in both]
    b = [rows_b[(it["id"], 0)]["score"] >= args.threshold for it in both]
    kappa_a, kappa_b = _kappa(labels, a), _kappa(labels, b)
    mc = st.mcnemar_exact(labels, a, b)
    interval = st.kappa_diff_interval(labels, a, b)

    print("\n=== PAIRED COMPARISON ===")
    print(f"A                  : {args.a}  ({_describe(rows_a)})")
    print(f"B                  : {args.b}  ({_describe(rows_b)})")
    print(f"items              : {len(both)} scored by both"
          + (f" ({len(items) - len(both)} left out)" if len(both) < len(items) else ""))
    print(f"label source       : {_source_summary(both)}")
    print("-" * 52)
    for name, kappa, judged in (("A", kappa_a, a), ("B", kappa_b, b)):
        conf = st.confusion(labels, judged)
        print(f"{name}: kappa {_kappa_text(kappa)}   matches label {conf['tp'] + conf['tn']}/{len(both)}"
              f"   false passes {conf['fp']}")
    print(f"only A matches     : {mc['a_only']}")
    print(f"only B matches     : {mc['b_only']}")
    print("exact McNemar p    : " + (f"{mc['p']:.3f}" if mc["p"] >= 0.001 else "below 0.001"))
    if interval:
        print(f"kappa A - kappa B  : {kappa_a - kappa_b:+.2f}  "
              f"95% bootstrap [{interval[0]:+.2f}, {interval[1]:+.2f}]")
    else:
        print("kappa A - kappa B  : no interval, every label is the same")
    print("\nIN PLAIN WORDS:", _compare_words(mc, interval, len(both)))
    if _judge_is_mock(rows_a) or _judge_is_mock(rows_b):
        print("MOCK scores are involved, so this only demonstrates the math.")
    if not _all_human(both):
        print("The labels are not all human, so 'better' here only means closer to another "
              "model's labels.")
    return 0


def _compare_words(mc, interval, n):
    differ = mc["a_only"] + mc["b_only"]
    if differ < st.MIN_DISCORDANT:
        most = st.wilson_interval(differ, n)[1]
        return (f"The sample is too small to tell. Only {differ} of {n} items separate A from B, and "
                f"fewer than {st.MIN_DISCORDANT} cannot reach p < 0.05 even if they all favor one "
                "side. This does not show that A and B are equally good: on new items like these "
                f"they could still differ up to {most:.0%} of the time.")
    by_match = by_kappa = None
    if mc["p"] < 0.05:
        by_match = "A" if mc["a_only"] > mc["b_only"] else "B"
    if interval and (interval[0] > 0 or interval[1] < 0):
        by_kappa = "A" if interval[0] > 0 else "B"
    if by_match and (interval is None or by_match == by_kappa):
        worse = "B" if by_match == "A" else "A"
        return f"{by_match} matches the labels more often than {worse}, by more than chance explains."
    if by_match != by_kappa:
        # Lopsided labels: passing everything matches often, yet kappa is 0. Small sets:
        # the bootstrap interval is too narrow, so on its own it does not pick a winner.
        return (f"No clear winner, because the two tests disagree. Counting matches favors "
                f"{by_match or 'neither'}; kappa, which discounts lucky matches, favors "
                f"{by_kappa or 'neither'}. Weigh the false passes above, and add labeled items "
                "before choosing.")
    if interval and max(-interval[0], interval[1]) <= CLOSE_KAPPA:
        return (f"No real difference: {differ} of {n} items separate A from B with no clear lean, "
                f"and the kappa gap is unlikely to be more than {CLOSE_KAPPA} either way.")
    return (f"The sample is too small to tell. {differ} of {n} items separate A from B, but the "
            "split is not one-sided enough to rule out chance. More labeled items are needed.")


def _add_common(p, judging=True):
    p.add_argument("--golden", default=str(GOLDEN), help="labeled JSONL (default: the shipped synthetic set)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--limit", type=int, default=0, help="only the first N items")
    if judging:
        p.add_argument("--mock", action="store_true", help="deterministic offline pseudo-judge")
        p.add_argument("--rubric", help="rubric text file (default: rubrics/signal-rationale-v1.txt)")
        p.add_argument("--out", help="cache scores in this JSONL and resume from it")


def main(argv=None):
    p = argparse.ArgumentParser(description="Week-4 PROOF harness for ai-trading-bot signal rationales.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("validate", help="judge the golden set, measure agreement with its labels")
    _add_common(pv)
    pv.add_argument("--scores", help="use the scores in this JSONL instead of calling a judge")
    pv.set_defaults(func=cmd_validate)

    pk = sub.add_parser("passk", help="run the judge k times per item, report how often it repeats itself")
    _add_common(pk)
    pk.add_argument("--k", type=int, default=5)
    pk.add_argument("--scores", help="use the repeat runs recorded in this JSONL instead of calling a judge")
    pk.set_defaults(func=cmd_passk)

    pc = sub.add_parser("compare", help="paired comparison of two score files on the same items")
    pc.add_argument("a", metavar="A.jsonl")
    pc.add_argument("b", metavar="B.jsonl")
    _add_common(pc, judging=False)
    pc.set_defaults(func=cmd_compare)

    args = p.parse_args(argv)
    if args.limit < 0:
        p.error("--limit cannot be negative")
    if not 0 < args.threshold <= 1:
        p.error("--threshold must be above 0 and at most 1, the range the judge scores in")
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
