#!/usr/bin/env python3
"""
numeric_check.py — do the numbers in a rationale match the data it was given?

A plain-code faithfulness check: no model, no key, same answer every time.
Standard library only. For each number in a rationale it works out which input
feature the sentence is talking about, compares the two, and returns:

    supported      matches the source value, allowing for rounding
    contradicted   the feature is clear and the value cannot be rounded into it
    unverifiable   no source value, unclear feature, or too close to call

It leans toward "unverifiable" when in doubt, but it matches wording with rules,
so new wording can still raise a false alarm. Read a contradiction before acting
on it. "Supported" is not proof either: a gap or drift given without a direction
("a 15% gap") is checked for size only.

It reads numbers only. A rationale can pass every check here and still reason
badly, so this narrows what a person or a judge must check. It does not replace
them.

    python harness/numeric_check.py             # summary over the real rationales
    python harness/numeric_check.py --verbose   # every number
    python harness/numeric_check.py --mutate    # corrupt numbers, count catches

In code: check(rationale, features, symbol) with the bot's feature names. Returns
and volatilities are fractions (0.05 = 5%); spread_pct is already in percent.
With the symbol given, numbers about other tickers are left alone.
"""
import argparse
import re
from collections import Counter

from build_real_set import REAL_SET, read_jsonl

SIGNED = {"post_earnings_return", "gap_day1", "drift_since_day1", "mom_12_1",
          "mom_6_1", "pct_from_52w_high"}
FRACTIONS = SIGNED | {"realized_vol_20d", "atm_iv"}
COUNTS = {"days_since_earnings", "open_interest"}

# How each feature is named in prose. Where spans overlap the longest one wins,
# so "IV rank" is not read as "IV". A bare "drift" can mean the move since day 1
# or since the print, so it lists both and either one can support the number.
_KEYWORDS = [
    (("sue",), r"\bSUE\b"),
    (("peer_surprise_pct",), r"\bpeer(?:[ _](?:EPS )?surprise(?:_pct)?)?\b"),
    (("vix",), r"\bVIX\b"),
    (("iv_rank",), r"\bIV[ _-]?(?:rank|percentile)\b"),
    (("atm_iv",), r"\bATM[ _]IV\b|\bimplied vol(?:atility)?\b|\bIV\b(?![ _-]?crush)"),
    (("realized_vol_20d",), r"\brealized[ _]vol(?:atility)?(?:_20d)?\b|\bRV\b"),
    # Not "the spread between IV and realized vol", nor a "vol spread".
    (("spread_pct",), r"(?<!vol )(?<!volatility )\bspreads?(?:_pct)?\b(?! between)"),
    (("open_interest",), r"\bopen[ _]interest\b|\bOI\b"),
    (("gap_day1",), r"(?<!vol )(?<!volatility )(?<!IV )(?<!RV )"
     r"\bgap(?:ped)?(?:[ _-]?(?:down|up))?(?:(?: on)?[ _-]day[ _-]?1)?\b(?! between)"),
    (("drift_since_day1",), r"\bdrift[ _-]since(?:[ _-]day[ _-]?1)?\b|\bsince[ _-]day[ _-]?1\b"),
    (("drift_since_day1", "post_earnings_return"),
     r"\bdrift(?:[ -](?:down|lower|higher|up))?\b"),
    (("post_earnings_return",),
     r"\bpost[ _-]earnings[ _-](?:return|momentum|move|gain)\b|\btotal(?: return)?\b|\bpost-print\b"),
    (("mom_12_1", "mom_6_1"), r"\b6(?:-month|M)?(?:- and | and |/)12(?:-month|M)(?: momentum)?\b"),
    (("mom_12_1",), r"\bmom_12_1\b|\b12(?:[ -]month|M)\b(?: momentum)?"),
    (("mom_6_1",), r"\bmom_6_1\b|\b6(?:[ -]month|M)\b(?: momentum)?"),
    (("pct_from_52w_high",), r"\b52[ -]?w(?:eek|k)?[ -]highs?\b|\bdrawdown\b"),
    (("spot",), r"\bspot\b"),
]
_KEYWORDS = [(fields, re.compile(rx, re.I)) for fields, rx in _KEYWORDS]

_NUMBER = re.compile(
    r"(?<![\w.])(?P<approx>~|≈|(?:about|around|roughly|nearly|almost|approximately) )?"
    r"(?P<sign>[+\-−–‑])?(?P<usd>\$)?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b|pct\b)|(?P<k>k\b))?", re.I)
# Digits that name a window ("day 1", "52-week", "35-DTE"), not a claim.
_WINDOW = re.compile(r"\bday[ _-]?\d+\b|\b\d+[ -]?(?:w|wk|weeks?|months?|M|DTE|delta)\b|\bT\+\d+\b", re.I)

_DAYS = re.compile(r"[ -]days?\b")
# "6 days after earnings" dates the report. "Sell 20 days after entry" and "the
# 60-day post-earnings window" do not, so the anchor must be named and "N-day" is out.
_DAYS_AFTER = re.compile(r" days? (?:already )?(?:elapsed )?(?:post|since|after|into)[ -](?:the |its )?"
                         r"(?:earnings|print|report|release|results|drift|event)\b", re.I)
_CONNECTS = re.compile(r"(?:[\s:=(]|\b(?:is|was|of|at|by|near|only|now|still|just)\b)*", re.I)
_LEADS_IN = re.compile(r"(?:\(|\bat |\bof |\bby )(?:only )?$")
_LISTED = re.compile(r"\s*(?:[,/&]|\band\b|\bvs\.?|\bversus\b)\s*(?:the |its )?", re.I)
# Words that end one claim and start the next: "58% relative to ATM IV".
_SEPARATES = re.compile(r"[,;:()—]|\b(?:and|or|but|with|while|than|to|vs|versus|against|"
                        r"exceeds?|dwarfs?|makes?|making|because|for|as|if|so|when)\b", re.I)
# Numbers that sit next to a feature without reporting its value.
_NOT_A_VALUE = re.compile(r"[ -]?(?:x\b|times\b|(?:vol |basis |percentage[ -])?points?\b|pts?\b|pp\b|"
                          r"bps\b|\+(?!\d)|[CP]\b|strike\b|delta\b)", re.I)
# "IV is 12% below realized vol", "89% of its high": measured against something else.
_RELATIVE = re.compile(r"\s(?:above|below|(?:higher|lower|more|less|wider|richer|cheaper) than|"
                       r"of (?:its|the|their|that|this))\b", re.I)
_LIMIT = re.compile(r"\b(?:above|below|under|over|beyond|within|more than|less than|at least|"
                    r"at most|up to|first|last|next|past)\s$", re.I)
# Words near a number that make it a plan, a norm or a comparison.
_NOT_REPORTED = re.compile(
    r"\b(?:if|expect\w*|target\w*|could|would|should|might|until|unless|stop|need\w*|requir\w*|"
    r"break-?even|exit\w*|sell|trim|average|median|typical\w*|historical\w*|usual\w*|normal\w*|"
    r"between|difference)\b|(?<!-)\bhold\b", re.I)
_OTHERS = re.compile(r"\b(?:peers?|sector|industry|index)\b", re.I)
_TICKER = re.compile(r"\b[A-Z]{2,5}\b")
_NOT_TICKERS = {"SUE", "VIX", "IV", "RV", "ATM", "OTM", "ITM", "OI", "PEAD", "DTE", "EPS", "YTD"}
_DOWN = re.compile(r"\b(?:down|lower|below|off|under|drawdown|declin\w+|loss|fell|drop\w*|negative)\b", re.I)
_UP = re.compile(r"\b(?:up|higher|above|gain\w*|rose|positive)\b", re.I)

# The bot computed realized vol with a half-finished bar for the current day,
# which was not saved. Rebuilding with spot as the close can move it this much.
REALIZED_VOL_ERROR = 1.0   # percentage points


def _quote_could_differ(field, claimed, actual):
    """One option quote is saved per day, but the bot can pull more than one. A
    small gap can be a tick in the quote, so it is not proof of an error."""
    if field == "atm_iv":
        return abs(claimed - actual) <= 3.0
    if field == "spread_pct":
        return actual > 0 and 0.5 <= claimed / actual <= 2.0
    return False


def _keywords(text):
    found = [(m.start(), m.end(), fields) for fields, rx in _KEYWORDS for m in rx.finditer(text)]
    found.sort(key=lambda k: (k[0] - k[1], k[0]))     # longest first
    kept = []
    for k in found:
        if all(k[1] <= o[0] or k[0] >= o[1] for o in kept):
            kept.append(k)
    return sorted(kept)


def _words(s):
    return len(re.findall(r"[\w'-]+", s))


def _attribute(text, m, keywords, prev_end, next_start):
    """Which feature is number `m` about? Returns (fields, clear, phrase).

    `clear` means the wording ties the number to the feature directly. Only a
    clear link can lead to "contradicted".
    """
    tail = text[m.end():next_start]
    if _DAYS.match(tail):
        return ("days_since_earnings",), bool(_DAYS_AFTER.match(tail)), ""
    if re.match(r" contracts\b", tail):
        return ("open_interest",), True, ""
    if m.group("usd"):
        return ("spot",), False, ""   # could be a strike or a target

    left = [k for k in keywords if prev_end <= k[0] and k[1] <= m.start()]
    right = [k for k in keywords if m.end() <= k[0] and k[1] <= next_start]
    before = text[left[-1][1]:m.start()] if left else ""
    after = text[m.end():right[0][0]] if right else ""
    # The phrase is kept to read "down", "below" and "up" for unsigned numbers.
    left_phrase = text[left[-1][0]:m.start()] if left else ""
    word_before = re.search(r"(\w+) \(?$", text[:m.start()])
    right_phrase = (word_before.group(1) + " " if word_before else "") + \
        (text[m.end():right[0][1]] if right else "")
    joined_right = bool(right) and _words(after) <= 3 and not _SEPARATES.search(after) \
        and (m.group("pct") or right[0][2][0] in COUNTS)

    # "gap and drift (+6%, +2%)": two names, then two numbers. Either may fit.
    if len(left) > 1 and _LISTED.fullmatch(text[left[-2][1]:left[-1][0]]) and _LISTED.fullmatch(tail):
        return left[-2][2] + left[-1][2], False, left_phrase
    # "(4.9% drift since)": inside brackets the name that follows comes first.
    if joined_right and text[:m.start()].endswith("(") and _words(after) <= 1:
        return right[0][2], True, right_phrase
    # "realized vol (71%)", "ATM IV of 29%"
    if left and _CONNECTS.fullmatch(before):
        return left[-1][2], True, left_phrase
    # "12-month momentum deeply negative (-20.7%)", "spread is very wide at ~5%"
    if left and _words(before) <= 5 and _LEADS_IN.search(before) \
            and not re.search(r"[,;)—]", before):
        return left[-1][2], True, left_phrase
    # "58% realized vol", "42% below its 52-week high"
    if joined_right:
        return right[0][2], True, right_phrase
    # Anything looser is a guess at the nearest name, never grounds for a flag.
    nearest = left[-1:] or right[:1]
    return (nearest[0][2] if nearest else ()), False, ""


def _close(claimed, actual, decimals, approx):
    """True if `claimed` is a fair way to print `actual`: rounded or cut off."""
    unit = 10.0 ** -decimals
    gap = abs(claimed - actual)
    if gap <= 0.55 * unit or (approx and gap <= unit):
        return True
    cut_off = int(abs(actual) / unit + 1e-9)
    return cut_off == round(abs(claimed) / unit) and claimed * actual > 0


def _count_fits(raw, claimed, actual, loose, field):
    if claimed == actual:
        return True
    if field == "days_since_earnings":
        return bool(loose) and abs(claimed - actual) <= 2
    zeros = len(raw) - len(raw.rstrip("0"))      # 1,183 is often written 1,200
    return abs(claimed - actual) <= 0.1 * actual and (bool(loose) or abs(claimed - actual) <= 0.5 * 10 ** zeros)


def _compare(m, field, actual, phrase):
    """Returns 'match', 'near' (could be another quote), 'unsigned' (right size, but
    the text never says it is a loss) or 'miss' for one feature."""
    raw = m.group("num").replace(",", "")
    decimals = len(raw.partition(".")[2])
    size, actual = float(raw), float(actual)
    if m.group("k"):
        size, decimals = size * 1000, decimals - 3
    readings = [(size, decimals)]
    if field in FRACTIONS:
        actual *= 100
        if not m.group("pct") and size < 3 and decimals:     # "a gap of 0.15"
            readings.append((size * 100, decimals - 2))

    sign, hit = {None: None, "+": 1}.get(m.group("sign"), -1), "match"
    if sign is None and field in SIGNED:
        down, up = bool(_DOWN.search(phrase)), bool(_UP.search(phrase))
        if field == "pct_from_52w_high" or (down and not up):
            sign = -1
        elif up and not down:
            sign = 1
        else:                                    # "a 15% gap": no direction claimed
            # But "12-month momentum of 13%" reads as a gain.
            if actual < 0 and field in ("mom_12_1", "mom_6_1", "post_earnings_return"):
                hit = "unsigned"
            actual = abs(actual)

    result = "miss"
    for value, dec in readings:
        value *= sign or 1
        if field in COUNTS:
            ok = _count_fits(raw, value, actual, m.group("approx") or m.group("k"), field)
        else:
            ok = _close(value, actual, dec, m.group("approx"))
        if ok or (field == "realized_vol_20d" and abs(value - actual) <= REALIZED_VOL_ERROR):
            return hit
        if _quote_could_differ(field, value, actual):
            result = "near"
    return result


def _verdict(m, fields, clear, phrase, features, symbol):
    """Returns (verdict, reason, the feature it was compared with)."""
    if not fields:
        return "unverifiable", "no feature named next to it", None
    text, name = m.string, fields[0]
    # The clause around the number, up to 40 characters past it.
    before = re.split(r"[,;:—]|\.\s", text[:m.start()])[-1]
    after = re.split(r"[,;:—]|\.\s", text[m.end():m.end() + 40])[0]
    if _NOT_A_VALUE.match(text, m.end()) or re.match(r"\s?[-–]\s?\d", text[m.end():]) \
            or re.search(r"\d%?[-–]$", text[:m.start("num")]):
        return "unverifiable", "a multiple, difference or range, not a value", name
    if name != "pct_from_52w_high" and _RELATIVE.match(after) \
            or name == "pct_from_52w_high" and re.match(r"\sof (?:its|the|their)\b", after) \
            or name not in SIGNED and re.search(r"\bby (?:only |just )?$", before):
        return "unverifiable", "measured against something else, not a value", name
    known = [f for f in fields if features.get(f) is not None]
    if not known:
        return "unverifiable", "no source value for " + name, name
    if m.group("pct") and name in COUNTS | {"spot"}:
        return "unverifiable", "a percentage, but " + name + " is not one", name
    # Before comparing: a peer's number can match this stock's by chance.
    tickers = [t for t in _TICKER.findall(before) if t not in _NOT_TICKERS]
    if _OTHERS.search(before) or (symbol and tickers and tickers[-1] != symbol):
        return "unverifiable", "about another company, not this stock", name
    results = {_compare(m, f, features[f], phrase): f for f in reversed(known)}
    if "match" in results:
        return "supported", "", results["match"]
    if "near" in results:
        return "unverifiable", "near the saved option quote, may be another pull that day", results["near"]
    if "unsigned" in results:
        return "unverifiable", "right size, but the source is a loss and the text does not say so", results["unsigned"]
    if _LIMIT.search(text[:m.start()]) or _NOT_REPORTED.search(before + " " + after):
        return "unverifiable", "a limit, a plan or a norm, not a reported value", name
    if not clear or len(known) < len(fields):
        return "unverifiable", "not clear which feature it refers to", name
    if name in FRACTIONS and not m.group("pct") and "." not in m.group("num"):
        return "unverifiable", "no percent sign, may not be a value", name
    return "contradicted", "source value differs", name


def check(rationale, features, symbol=None):
    """Check every number in `rationale` against `features`.

    Returns one dict per number: text, start, feature, source, verdict, reason.
    """
    rationale = rationale or ""
    keywords = _keywords(rationale)
    windows = [k[:2] for k in keywords] + [w.span() for w in _WINDOW.finditer(rationale)]
    numbers = [m for m in _NUMBER.finditer(rationale)
               if not any(a <= m.start("num") < b for a, b in windows)]
    # Only text between this number and its neighbors, inside one clause, counts.
    walls = [w.span() for w in re.finditer(r"[;—]|\.\s", rationale)]
    out = []
    for i, m in enumerate(numbers):
        lo = numbers[i - 1].end() if i else 0
        hi = numbers[i + 1].start() if i + 1 < len(numbers) else len(rationale)
        lo = max([lo] + [b for a, b in walls if b <= m.start()])
        hi = min([hi] + [a for a, b in walls if a >= m.end()])
        fields, clear, phrase = _attribute(rationale, m, keywords, lo, hi)
        verdict, reason, field = _verdict(m, fields, clear, phrase, features, symbol)
        out.append({"text": m.group(0).strip(), "start": m.start(), "feature": field,
                    "source": features.get(field), "verdict": verdict, "reason": reason})
    return out


# ---------- command line ----------

def load_rows(path=REAL_SET):
    rows = read_jsonl(path)
    for row in rows:
        gone = [k for k in ("id", "rationale", "features") if k not in row]
        if gone:
            raise SystemExit(f"{path}: row {row.get('id')} has no {', '.join(gone)}, so it cannot be checked")
    return rows


def check_row(row, text=None):
    """check() for one row of real_rationales.jsonl, whose signal reads "TSLA: lean down"."""
    symbol = row.get("signal", "").partition(":")[0]
    return check(row["rationale"] if text is None else text, row["features"], symbol or None)


def _context(text, r):
    a, b = max(0, r["start"] - 45), r["start"] + len(r["text"]) + 30
    return text[a:b].replace("\n", " ")


def _print_summary(rows, verbose):
    counts, reasons = Counter(), Counter()
    flagged = []
    for row in rows:
        for r in check_row(row):
            counts[r["verdict"]] += 1
            if r["verdict"] == "unverifiable":
                reasons[r["reason"]] += 1
            if r["verdict"] == "contradicted":
                flagged.append((row, r))
            if verbose:
                print(f"{row['id']:<22} {r['verdict']:<13} {r['text']:<8} "
                      f"{r['feature'] or '-':<21} source={r['source']}  {r['reason']}")
    total = sum(counts.values())
    copies = sum(1 for r in rows if r.get("duplicate_of"))
    print(f"\n{total} numbers in {len(rows)} rationales"
          + (f" ({copies} is a repeat of another row)" if copies else ""))
    for v in ("supported", "contradicted", "unverifiable"):
        print(f"  {v:<13} {counts[v]:>4}  {counts[v] / total if total else 0:.0%}")
    print("why unverifiable:")
    for reason, n in reasons.most_common():
        print(f"  {n:>4}  {reason}")
    print("contradicted, read each one before believing it:" if flagged else "contradicted: none")
    for row, r in flagged:
        print(f"  {row['id']}: {r['text']} vs {r['feature']}={r['source']}\n"
              f"      ...{_context(row['rationale'], r)}...")


def _corrupt(text, r, how):
    """Rewrite one number in a rationale. Returns new text, or None if n/a."""
    m = _NUMBER.match(text, r["start"])
    a, b = m.span("num")
    raw = m.group("num").replace(",", "")
    if how == "sign":
        if not m.group("sign") or r["feature"] not in SIGNED or float(raw) == 0:
            return None
        s = m.start("sign")
        return text[:s] + ("+" if m.group("sign") != "+" else "-") + text[s + 1:]
    decimals = len(raw.partition(".")[2])
    new = f"{float(raw) * how:.{decimals}f}"
    return None if new == raw else text[:a] + new + text[b:]


def _print_mutations(rows):
    """Recall on planted errors. These are synthetic, not errors a model made."""
    print("\nPlanted errors: each supported number is changed, one at a time.")
    for how, label in ((1.5, "size x1.5"), (3.0, "size x3"), ("sign", "sign flipped")):
        caught, total, missed = 0, 0, Counter()
        for row in rows:
            if row.get("duplicate_of"):
                continue
            for r in check_row(row):
                bad = _corrupt(row["rationale"], r, how) if r["verdict"] == "supported" else None
                if bad is None:
                    continue
                total += 1
                now = next(x for x in check_row(row, bad) if x["start"] == r["start"])
                if now["verdict"] == "contradicted":
                    caught += 1
                else:
                    missed[r["feature"]] += 1
        rate = caught / total if total else 0
        print(f"  {label:<13} caught {caught}/{total} ({rate:.0%})"
              + ("   missed: " + ", ".join(f"{f} {n}" for f, n in missed.most_common()) if missed else ""))


def main():
    p = argparse.ArgumentParser(description="Check rationale numbers against their source data.")
    p.add_argument("path", nargs="?", default=str(REAL_SET))
    p.add_argument("--verbose", action="store_true", help="print every number")
    p.add_argument("--mutate", action="store_true", help="plant errors and count how many are caught")
    args = p.parse_args()
    rows = load_rows(args.path)
    _print_summary(rows, args.verbose)
    if args.mutate:
        _print_mutations(rows)


if __name__ == "__main__":
    main()
