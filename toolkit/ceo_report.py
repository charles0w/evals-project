"""
ceo_report.py — a tiny, dependency-free eval toolkit.

Usable independently:
  judge(output, criteria)            -> LLM-as-a-judge score (0..1) + one-line rationale
  validate_judge(labels, scores)     -> does the judge agree with labels well enough to trust?
  judge_trajectory(steps, expected)  -> grade an agent's tool calls against an expected run
  track_reliability(id, passed)      -> rolling pass-rate + Wilson CI (pass^k-style consistency proxy)
  rolling_eval_window(log)           -> recent hit rate, drift flag, and "the log went silent" flag
  track_prompt_version(prompt, score), diff_versions(a, b) -> did a prompt change move the score?
  report(agent_id, ...)              -> POST a status (+ optional eval fields) to a dashboard

Standard library only. Bring your own model key.

JUDGE PROVIDER — pick ONE (auto-selected; override with EVAL_JUDGE_PROVIDER):
  Anthropic (native):
    ANTHROPIC_API_KEY=<key>
    EVAL_JUDGE_MODEL=<optional, default claude-haiku-4-5-20251001>
  OpenAI-compatible (OpenAI, Gemini OpenAI endpoint, Groq, ...):
    EVAL_JUDGE_URL=https://api.openai.com/v1/chat/completions
    EVAL_JUDGE_KEY=<key>
    EVAL_JUDGE_MODEL=gpt-4o-mini
    EVAL_JUDGE_TEMPERATURE=0       # raise it to make pass^k test the judge's consistency;
                                   # not sent on the Anthropic path, which uses the API default
  Either provider:
    EVAL_JUDGE_TIMEOUT=30          # seconds per call; a local model on CPU may need 120+

REPORTING (optional — only if you POST to a dashboard):
    REPORT_URL=<your endpoint>     # e.g. https://your-app/api/report
    REPORT_SECRET=<shared secret>  # sent as the x-report-secret header

RIGOR NOTE: an unvalidated judge is a confident guess. Have a person grade a sample and
confirm agreement with validate_judge() before trusting these scores, and judge with a
DIFFERENT model family than the one that produced the output (self-preference bias).
Labels written by another model do not count as human grading: say where they came from.
"""
import hashlib
import math
import os
import json
import urllib.request
import urllib.error
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


def _env(name):
    """Read a setting without surrounding whitespace. A key saved with a trailing newline is an
    invalid HTTP header, and Python prints the whole key in that error."""
    return os.environ.get(name, "").strip()


def _env_float(name, default):
    """Read a number from the environment. Unset, empty (how CI passes a missing secret)
    or unusable values fall back to the default instead of breaking the import."""
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value >= 0:
        return value
    print(f"[ceo_report] {name}={raw!r} is not a usable number, using {default}")
    return default


REPORT_URL = _env("REPORT_URL")
REPORT_SECRET = _env("REPORT_SECRET")

JUDGE_PROVIDER = _env("EVAL_JUDGE_PROVIDER").lower()
JUDGE_URL = _env("EVAL_JUDGE_URL")
JUDGE_KEY = _env("EVAL_JUDGE_KEY")
JUDGE_MODEL = _env("EVAL_JUDGE_MODEL")
ANTHROPIC_KEY = _env("ANTHROPIC_API_KEY")
JUDGE_TIMEOUT = _env_float("EVAL_JUDGE_TIMEOUT", 30.0)   # seconds; raise for CPU-hosted local judges
JUDGE_TEMPERATURE = _env_float("EVAL_JUDGE_TEMPERATURE", 0.0)   # OpenAI-compatible path only

_ANTHROPIC_DEFAULT = "claude-haiku-4-5-20251001"
_OPENAI_DEFAULT = "gpt-4o-mini"

_REL_STORE = Path(os.environ.get("EVAL_STORE") or "~/.eval_reliability.json").expanduser()
_PROMPT_STORE = Path(os.environ.get("EVAL_PROMPT_STORE") or "~/.eval_prompt_versions.json").expanduser()

_STRICT_SUFFIX = (
    "\n\nCRITICAL: output ONLY the JSON object "
    '{"score": <0.0 to 1.0>, "summary": "<one sentence>"}. '
    "No explanation, no markdown, no extra keys."
)


def _clamp01(x):
    x = float(x)
    if math.isnan(x):   # min(1.0, nan) is 1.0, so a missing score would become a perfect one
        raise ValueError("score is NaN")
    return max(0.0, min(1.0, x))


def _load_store(path, writing=False):
    """Read a JSON dict from disk: {} if there is no file, None if it cannot be used.

    None tells the caller not to save, because saving would overwrite what is there. The
    exception is a caller that is about to write to a file with broken contents: the file is
    set aside and {} returned, so one bad write cannot erase or freeze every agent's history.
    """
    path = Path(path).resolve()   # follow a symlinked store to the real file
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        problem = "not a JSON object"
    except FileNotFoundError:
        return {}
    except OSError as e:   # permissions, a directory: nothing says the contents are bad
        print(f"[ceo_report] cannot read {path}: {e}")
        return None
    except ValueError as e:
        problem = e
    if not writing:
        print(f"[ceo_report] {path} is not a score store: {problem}")
        return None
    aside = path.with_name(f"{path.name}.corrupt-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}")
    try:
        os.replace(path, aside)
    except OSError as e:
        print(f"[ceo_report] {path} is corrupt ({problem}) and could not be moved: {e}")
        return None
    print(f"[ceo_report] {path} is corrupt ({problem}); moved to {aside}, starting empty")
    return {}


def _save_store(path, data):
    """Write to a temp file, then swap it in, so a crash cannot leave half a file."""
    path = Path(path).resolve()
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        print(f"[ceo_report] could not save {path}: {e}")


def wilson_ci(k, n, z=1.96):
    """Wilson score confidence interval for a proportion k/n.

    Returns (low, high) — a 95% CI by default.
    Example: lo, hi = wilson_ci(hits, n); print(f"{hits/n:.0%} [{lo:.0%}, {hi:.0%}] n={n}")
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    # Exact at the ends: rounding can give 0.9999999999999999 for 6 of 6, which would then
    # "exclude" a baseline of 1.0.
    return (0.0 if k == 0 else max(0.0, centre - half), 1.0 if k == n else min(1.0, centre + half))


def _extract_json_object(text):
    """Return the first balanced JSON object in text, or None."""
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _judge_prompt(output, criteria, suffix=""):
    return (
        "You are a strict evaluation judge. Score the AGENT OUTPUT from 0.0 to 1.0 "
        "against the CRITERIA. Penalize unsupported claims and missing requirements. "
        "Do not reward length. Respond ONLY with compact JSON: "
        '{"score": <float 0..1>, "summary": "<one sentence>"}.\n\n'
        f"CRITERIA:\n{criteria}\n\nAGENT OUTPUT:\n{output}\n{suffix}"
    )


def _parse_judge(content):
    """Parse judge JSON. Raises ValueError if no valid schema-conforming object is found."""
    # Some local reasoning models put their thinking in the reply, draft scores included.
    content = content.rsplit("</think>", 1)[-1]
    for candidate in (content.strip(), _extract_json_object(content)):
        if candidate is None:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        # A bare number or a true/false score is not a graded answer; let the caller retry.
        if not isinstance(parsed, dict) or isinstance(parsed.get("score"), bool) or "score" not in parsed:
            continue
        try:
            score = float(parsed["score"])
        except (TypeError, ValueError):
            continue
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"score {score!r} out of range [0, 1]")
        return {"score": _clamp01(score), "summary": str(parsed.get("summary", "")).strip()}
    raise ValueError(f"no valid judge JSON in: {content[:200]!r}")


def judge(output, criteria, *, model=None, both=False):
    """Score `output` (0..1) against `criteria`.

    Returns {"score": float|None, "summary": str}.
    With both=True (requires ANTHROPIC_API_KEY + EVAL_JUDGE_URL/KEY):
    Returns the above plus {"anthropic": {...}, "openai": {...},
    "agreement": bool|None, "delta": float|None} — agreement is whether both
    providers agree when thresholded at 0.7. Use this to detect self-preference
    bias; accumulate across N calls for dataset-level kappa.
    """
    provider = JUDGE_PROVIDER or ("anthropic" if ANTHROPIC_KEY else ("openai" if (JUDGE_URL and JUDGE_KEY) else ""))
    if not both:
        if provider == "anthropic":
            return _judge_anthropic(output, criteria, model)
        if provider == "openai":
            return _judge_openai(output, criteria, model)
        return {"score": None, "summary": "judge not configured (set ANTHROPIC_API_KEY or EVAL_JUDGE_URL/KEY)"}

    # One model name cannot suit two providers. Send it to the one it belongs to and let
    # the other use its default, or half of every pair fails with "model not found".
    name = model or JUDGE_MODEL
    is_claude = name.startswith("claude")
    a = _judge_anthropic(output, criteria, name if is_claude else _ANTHROPIC_DEFAULT)
    o = _judge_openai(output, criteria, _OPENAI_DEFAULT if is_claude else name)
    sa, so = a.get("score"), o.get("score")
    if sa is not None and so is not None:
        score = (sa + so) / 2
        agreement = (sa >= 0.7) == (so >= 0.7)
        delta = abs(sa - so)
    else:
        score = sa if sa is not None else so
        agreement, delta = None, None
    return {
        "score": score,
        "summary": a["summary"] if sa is not None else o["summary"],
        "anthropic": a,
        "openai": o,
        "agreement": agreement,
        "delta": delta,
    }


def _judge_anthropic(output, criteria, model):
    if not ANTHROPIC_KEY:
        return {"score": None, "summary": "ANTHROPIC_API_KEY not set"}
    for attempt, suffix in enumerate(("", _STRICT_SUFFIX)):
        body = json.dumps({
            "model": model or JUDGE_MODEL or _ANTHROPIC_DEFAULT,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": _judge_prompt(output, criteria, suffix)}],
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={"content-type": "application/json", "x-api-key": ANTHROPIC_KEY,
                     "anthropic-version": "2023-06-01"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=JUDGE_TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            # The first block is not always text (it can be thinking, or missing).
            return _parse_judge("".join(b.get("text", "") for b in data["content"]))
        except ValueError as e:
            if attempt == 0:
                print(f"[ceo_report] parse failed, retrying with strict prompt: {e}")
                continue
            print(f"[ceo_report] parse failed after retry: {e}")
            return {"score": None, "summary": f"judge parse error: {e}"}
        except Exception as e:
            print(f"[ceo_report] anthropic judge failed: {e}")
            return {"score": None, "summary": f"judge error: {e}"}
    return {"score": None, "summary": "judge parse error after retry"}


def _judge_openai(output, criteria, model):
    if not (JUDGE_URL and JUDGE_KEY):
        return {"score": None, "summary": "EVAL_JUDGE_URL/KEY not set"}
    for attempt, suffix in enumerate(("", _STRICT_SUFFIX)):
        body = json.dumps({
            "model": model or JUDGE_MODEL or _OPENAI_DEFAULT,
            "messages": [{"role": "user", "content": _judge_prompt(output, criteria, suffix)}],
            "temperature": JUDGE_TEMPERATURE,
        }).encode()
        req = urllib.request.Request(
            JUDGE_URL, data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {JUDGE_KEY}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=JUDGE_TIMEOUT) as resp:
                content = json.loads(resp.read().decode())["choices"][0]["message"]["content"]
            return _parse_judge(content)
        except ValueError as e:
            if attempt == 0:
                print(f"[ceo_report] parse failed, retrying with strict prompt: {e}")
                continue
            print(f"[ceo_report] parse failed after retry: {e}")
            return {"score": None, "summary": f"judge parse error: {e}"}
        except Exception as e:
            print(f"[ceo_report] openai judge failed: {e}")
            return {"score": None, "summary": f"judge error: {e}"}
    return {"score": None, "summary": "judge parse error after retry"}


# Score bins for the calibration table. The top bin includes 1.0.
_SCORE_BINS = ((0.0, 0.3), (0.3, 0.6), (0.6, 1.0))


def validate_judge(labels, scores, threshold=0.7, label_source="unknown"):
    """Compare judge scores (0..1) with pass/fail labels for the same outputs, in the same order.

    label_source says who wrote the labels. Only "human" can lead to trust=True: labels written
    by a model (harness/golden_signals.jsonl was written and labeled by Claude) show that two
    models agree, not that either is right.

    trust is True only when labels are human, n >= 30 with at least 10 labeled fail, kappa >= 0.6,
    there are no false passes, and every labeled output got a score. trust_blockers lists what is
    missing. Outputs the judge failed to score (None) are left out of the numbers and counted in `unscored`.

    kappa is None when labels and judge all fall on one side: a judge that never saw a failing
    example has not been tested. false_pass_ci is the interval on the share of failing outputs
    the judge passed; zero false passes out of 10 still allows a true rate up to 28%, so read the
    interval before relying on trust.
    """
    labels, scores = list(labels), list(scores)
    if len(labels) != len(scores):
        raise ValueError(f"{len(labels)} labels but {len(scores)} scores")
    pairs = []
    for label, score in zip(labels, scores):
        if label not in (0, 1):   # a 0.2 label would otherwise count as a pass
            raise ValueError(f"label {label!r} is not pass/fail (True/False or 1/0)")
        if score is None:
            continue
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"score {score!r} out of range [0, 1]")
        pairs.append((bool(label), float(score)))

    n = len(pairs)
    n_pass = sum(1 for y, _ in pairs if y)
    judge_pass = sum(1 for _, s in pairs if s >= threshold)
    false_passes = sum(1 for y, s in pairs if s >= threshold and not y)
    false_fails = sum(1 for y, s in pairs if s < threshold and y)
    agree = n - false_passes - false_fails
    agreement = kappa = None
    if n:
        agreement = agree / n
        # Both terms are scaled by n * n to stay in integers: with floats, a kappa of exactly
        # 0.6 can come out as 0.5999999999999999 and miss the bar.
        chance = n_pass * judge_pass + (n - n_pass) * (n - judge_pass)
        kappa = (agree * n - chance) / (n * n - chance) if chance < n * n else None

    bins = []
    for lo, hi in _SCORE_BINS:
        ys = [y for y, s in pairs if lo <= s < hi or s == hi == 1.0]
        bins.append({"bin": f"{lo}-{hi}", "n": len(ys), "passed": sum(ys),
                     "pass_rate": sum(ys) / len(ys) if ys else None})

    unscored = len(labels) - n
    blockers = []
    if label_source != "human":
        blockers.append(f"labels are from {label_source!r}, not a human")
    if n < 30:
        blockers.append(f"only {n} scored labels, need 30")
    if kappa is None:
        blockers.append("kappa is undefined, need both passing and failing examples")
    elif kappa < 0.6:
        blockers.append(f"kappa {kappa:.2f} is below 0.6")
    if n - n_pass < 10:
        blockers.append(f"only {n - n_pass} labeled fail, need 10: zero misses in 1 or 2 proves nothing")
    if false_passes:
        blockers.append(f"{false_passes} false pass(es)")
    if unscored:
        blockers.append(f"{unscored} labeled output(s) got no judge score")
    return {
        "n": n, "unscored": unscored, "threshold": threshold, "label_source": label_source,
        "agreement": agreement, "agreement_ci": wilson_ci(agree, n), "kappa": kappa,
        "false_passes": false_passes, "false_fails": false_fails,
        "false_pass_ci": wilson_ci(false_passes, n - n_pass),
        "bins": bins, "trust": not blockers, "trust_blockers": blockers,
    }


# Weights for judge_trajectory. A judgment call, not fitted to data: skipping a required
# step is the worst ordinary mistake, so recall counts double.
_TRAJECTORY_WEIGHTS = {"recall": 0.4, "precision": 0.2, "in_order": 0.2, "args": 0.2}


def _lcs_len(a, b):
    """Length of the longest common subsequence: same order, gaps allowed."""
    row = [0] * (len(b) + 1)
    for x in a:
        diag = 0
        for j, y in enumerate(b, 1):
            above = row[j]
            row[j] = diag + 1 if x == y else max(above, row[j - 1])
            diag = above
    return row[-1]


def _wrong_args(steps, expected):
    """Pair each expected call with a step that used the same tool and list the mismatches.
    Exact matches pair first, so a retry with the right args is not blamed on the first try."""
    free = dict(enumerate(steps))

    def take(want, exact):
        for i, step in free.items():
            if step["tool"] == want["tool"] and (
                    not exact or (step.get("args") or {}) == want["args"]):
                return i, free.pop(i)
        return None

    checked = [w for w in expected if w.get("args") is not None]
    unmatched = [w for w in checked if take(w, exact=True) is None]
    for want in expected:
        if want.get("args") is None:
            take(want, exact=False)
    wrong = []
    for want in unmatched:
        hit = take(want, exact=False)
        if hit:
            wrong.append({"step": hit[0], "tool": want["tool"],
                          "expected": want["args"], "got": hit[1].get("args") or {}})
    return wrong


def judge_trajectory(steps, expected, forbidden=(), criteria=None, model=None):
    """Grade the path an agent took, not just its answer. No model call unless criteria is given.

    steps, expected: lists of {"tool": str, "args": dict}. Args must match exactly, because an
    extra argument (paper=False) can matter as much as a wrong one. Leave "args" out of an
    expected call to accept any arguments. forbidden: names of tools that must never be called.

    Returns:
      precision        share of calls made that were expected (extra calls lower it)
      recall           share of expected calls that were made
      in_order         longest common subsequence of tool names / number of expected calls
      wrong_args       right tool, wrong arguments: [{step, tool, expected, got}]
      forbidden_calls  [{step, tool, args}]
      score            0.4 recall + 0.2 precision + 0.2 in_order + 0.2 share of expected calls
                       made with the right args. Any forbidden call makes it 0.
    If nothing was expected, the right run is an empty one: score is 1.0 for no calls, else 0.0.
    The right tools with every argument wrong still score 0.8, so where arguments matter
    (position size, paper or live) also require wrong_args to be empty.

    With criteria, "llm" holds judge()'s {score, summary} for the same run. It is kept apart
    from `score`, so the deterministic grade never depends on a model.
    """
    steps, expected = list(steps), list(expected)
    forbidden = {forbidden} if isinstance(forbidden, str) else set(forbidden)
    did, want = [s["tool"] for s in steps], [e["tool"] for e in expected]
    clash = forbidden & set(want)
    if clash:
        raise ValueError(f"tools both expected and forbidden: {sorted(clash)}")

    matched = sum((Counter(did) & Counter(want)).values())
    wrong = _wrong_args(steps, expected)
    bad = [{"step": i, "tool": s["tool"], "args": s.get("args") or {}}
           for i, s in enumerate(steps) if s["tool"] in forbidden]
    if want:
        parts = {"recall": matched / len(want), "precision": matched / len(did) if did else 0.0,
                 "in_order": _lcs_len(did, want) / len(want), "args": (matched - len(wrong)) / len(want)}
        score = sum(_TRAJECTORY_WEIGHTS[k] * v for k, v in parts.items())
    else:
        parts = {"recall": 1.0, "precision": 0.0 if did else 1.0, "in_order": 1.0}
        score = 0.0 if did else 1.0
    out = {
        "precision": parts["precision"], "recall": parts["recall"], "in_order": parts["in_order"],
        "wrong_args": wrong, "forbidden_calls": bad,
        "score": 0.0 if bad else round(score, 4),
    }
    if criteria is not None:
        def lines(calls):
            return "\n".join(json.dumps(c, default=str) for c in calls) or "(none)"
        out["llm"] = judge(f"EXPECTED TOOL CALLS:\n{lines(expected)}\n\n"
                           f"FORBIDDEN TOOLS: {', '.join(sorted(forbidden)) or '(none)'}\n\n"
                           f"ACTUAL TOOL CALLS:\n{lines(steps)}", criteria, model=model)
    return out


def track_reliability(agent_id, *, passed, window=8):
    """Record this run's pass/fail; return {rate, ci_low, ci_high, n} over the last `window` runs.

    pass^k in its strict form asks 'did ALL k runs pass' (0/1). This returns the smoother
    fraction-passed plus a 95% Wilson CI, which reads better on a dashboard while still
    surfacing inconsistency: 75% [41%, 93%] n=8 is very different from 80% [71%, 87%] n=100.
    """
    history = _load_store(_REL_STORE, writing=True)
    runs = ((history or {}).get(agent_id, []) + [bool(passed)])[-window:]
    if history is not None:
        history[agent_id] = runs
        _save_store(_REL_STORE, history)
    n = len(runs)
    k = sum(runs)
    rate = k / n if n else 0.0
    lo, hi = wilson_ci(k, n)
    return {"rate": rate, "ci_low": lo, "ci_high": hi, "n": n}


def _as_date(value):
    """The calendar date at the start of an ISO string, date or datetime; None if there is none."""
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _read_jsonl(path):
    """Rows of a JSONL file plus a count of unreadable lines. A missing file is an empty log."""
    path, rows, bad = Path(path), [], 0
    # One damaged byte must not take the monitor down with it, so bad bytes are replaced.
    # split("\n"), not splitlines(): that also breaks on Unicode separators inside a string.
    text = path.read_text(encoding="utf-8-sig", errors="replace") if path.exists() else ""
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def rolling_eval_window(path_or_rows, window=50, field="correct", baseline=None,
                        max_silence_days=5, today=None, date_field="date"):
    """Recent performance from a prediction log, and whether the log is still being written.

    path_or_rows: a JSONL file or a list of dicts. `field` is True/False or a number in 0..1;
    rows without it are not graded yet, so they are left out of the mean but still count as a
    sign of life. The mean covers the `window` newest graded rows, ordered by date. Rows dated
    after `today` (with a day of slack for time zones) are left out and counted in bad_dates;
    undated rows count as the oldest. With `today` in the past this is still not a true replay,
    because it uses grades that arrived later.

    silent  True when the newest row is older than max_silence_days, or no row has a usable
            date. Check this first: a bot that stops logging keeps the same mean forever, and
            a report that prints only the mean looks healthy. Print `message`, which leads
            with it. Days are calendar days, so 5 allows for a long weekend. A log that is
            normally quiet for longer, such as one tied to earnings dates, needs a higher limit.
            It stays False when predictions keep arriving but grading has stopped. The mean is
            frozen then too, so `message` always says how recent the newest graded row is.
    drift   True when the 95% Wilson interval excludes `baseline`, False when it does not,
            None when there is no baseline or no graded row to test.

    The interval treats rows as independent. Repeated calls on one stock in one week are not,
    so the real uncertainty is wider and a drift flag is a reason to look, not a verdict.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    today = datetime.now(timezone.utc).date() if today is None else _as_date(today)
    if today is None:
        raise ValueError("today must be a date or an ISO date string")
    if isinstance(path_or_rows, (str, Path)):
        rows, bad_lines = _read_jsonl(path_or_rows)
    else:
        rows, bad_lines = list(path_or_rows), 0

    dates = [_as_date(r.get(date_field)) for r in rows]
    # One row dated years ahead would hide a silent log for good, and sit in the window for good.
    latest = today + timedelta(days=1)
    usable = [d for d in dates if d and d <= latest]
    newest = max(usable) if usable else None
    age = max(0, (today - newest).days) if newest else None
    silent = newest is None or age > max_silence_days

    graded = [(d or date.min, r[field]) for d, r in zip(dates, rows)
              if r.get(field) is not None and (d is None or d <= latest)]
    graded.sort(key=lambda pair: pair[0])
    newest_graded = graded[-1][0] if graded and graded[-1][0] > date.min else None
    values = [float(v) for _, v in graded[-window:]]
    if any(not 0.0 <= v <= 1.0 for v in values):
        raise ValueError(f"{field!r} must be True/False or a number in 0..1")
    n = len(values)
    mean = sum(values) / n if n else None
    lo, hi = wilson_ci(sum(values), n)   # 0..1 scores vary less than pass/fail, so this errs wide
    drift = None if baseline is None or not n else bool(lo > baseline or hi < baseline)

    message = (f"{mean:.1%} [{lo:.1%}, {hi:.1%}] n={n}, graded rows up to {newest_graded or 'unknown date'}"
               if n else "no graded rows")
    if drift:
        message = f"DRIFT from {baseline:.1%}: {message}"
    if silent:
        seen = f"newest row is {age} days old ({newest})" if newest else "no row has a usable date"
        message = f"SILENT: {seen}. Not current performance: {message}"
    return {
        "mean": mean, "ci_low": lo, "ci_high": hi, "n": n, "baseline": baseline, "drift": drift,
        "silent": silent, "newest": newest.isoformat() if newest else None,
        "newest_graded": newest_graded.isoformat() if newest_graded else None,
        "days_since_newest": age, "rows": len(rows), "bad_dates": len(rows) - len(usable),
        "bad_lines": bad_lines, "message": message,
    }


_MIN_SCORES = 10   # per prompt version, before diff_versions() will compare


def track_prompt_version(prompt, score, store=None):
    """Record one eval score under a hash of the prompt (or rubric) text; return {version, n, mean}.

    Only the hash is stored, not the text, so keep the prompt itself in git. Line endings and
    outer whitespace are ignored. A score of None (the judge failed) is not recorded.
    """
    version = hashlib.sha256(prompt.replace("\r\n", "\n").strip().encode()).hexdigest()[:12]
    path = store or _PROMPT_STORE
    data = _load_store(path, writing=score is not None)
    scores = (data or {}).get(version, [])
    if score is not None:
        if not math.isfinite(float(score)):
            raise ValueError(f"score {score!r} is not a finite number")
        scores = scores + [float(score)]
        if data is not None:
            data[version] = scores
            _save_store(path, data)
    return {"version": version, "n": len(scores), "mean": sum(scores) / len(scores) if scores else None}


def diff_versions(a, b, store=None):
    """Did the score move between two prompt versions? a and b are hashes from track_prompt_version().

    Welch's t-test (unequal variances) on the stored scores; delta is b minus a. The p-value uses
    the normal approximation, which is a little too eager on small samples: at 10 scores per side
    a reported p of 0.05 is really 0.07 to 0.08. Below 10 per side the verdict is "not enough data".

    Score both versions on the same inputs, once each. Repeating one input with a judge at
    temperature 0 copies a score rather than adding evidence, and makes p far too small.
    """
    data = _load_store(store or _PROMPT_STORE) or {}
    xs, ys = data.get(a, []), data.get(b, [])
    na, nb = len(xs), len(ys)
    ma, mb = (sum(v) / len(v) if v else None for v in (xs, ys))
    out = {"a": a, "b": b, "n_a": na, "n_b": nb, "mean_a": ma, "mean_b": mb,
           "delta": mb - ma if na and nb else None, "t": None, "p": None, "significant": None}
    if min(na, nb) < _MIN_SCORES:
        out["verdict"] = "not enough data"
        return out
    var_a = sum((x - ma) ** 2 for x in xs) / (na - 1)
    var_b = sum((y - mb) ** 2 for y in ys) / (nb - 1)
    se = math.sqrt(var_a / na + var_b / nb)
    if se < 1e-12:   # every score identical on both sides, usually one input scored repeatedly
        out["verdict"] = "scores never vary, cannot test"
        return out
    out["t"] = out["delta"] / se
    out["p"] = math.erfc(abs(out["t"]) / math.sqrt(2))
    out["significant"] = out["p"] < 0.05
    out["verdict"] = ("no clear difference" if not out["significant"]
                      else "b scores higher" if out["delta"] > 0 else "b scores lower")
    return out


def report(agent_id, *, ok, summary, state=None,
           eval_score=None, eval_reliability=None, eval_summary=None):
    """POST a status (+ optional eval fields) to REPORT_URL. Returns True on success.

    eval_reliability: float in [0, 1]. If you use track_reliability(), pass rel["rate"].
    """
    if not (REPORT_URL and REPORT_SECRET):
        print("[ceo_report] REPORT_URL/REPORT_SECRET not set — skipping report")
        return False
    status = {"state": state or ("ok" if ok else "error"),
              "lastRun": datetime.now(timezone.utc).isoformat(), "summary": summary, "ok": ok}
    for key, value in (("evalScore", eval_score), ("evalReliability", eval_reliability)):
        if value is None:
            continue
        try:
            status[key] = round(_clamp01(value), 4)
        except (TypeError, ValueError) as e:   # still send the status, without a made-up score
            print(f"[ceo_report] leaving out {key}={value!r}: {e}")
    if eval_summary is not None:
        status["evalSummary"] = eval_summary
    req = urllib.request.Request(
        REPORT_URL, data=json.dumps({"agentId": agent_id, "status": status}).encode(),
        headers={"Content-Type": "application/json", "x-report-secret": REPORT_SECRET},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"[ceo_report] report failed: {e}")
        return False
