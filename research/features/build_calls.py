"""How managers and analysts talk on earnings calls: one row per call, from the raw transcripts.

python3 -I build_calls.py extract K N   worker K of N: text -> counts, saved in parts/ (about 15 min on 3 workers)
python3 -I build_calls.py assemble      parts/ -> features/calls.parquet (one minute)

Timing: the table only has a date, so a call held on session t counts as public from the open of t+2 (s = t+1).
"""
import collections
import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

B6 = Path(os.environ["SIGNAL_WORK"]) / "b6"
W = B6 / "work/calls"
RAW = B6 / "data/yh/data/US/stock_earning_call_transcripts.parquet"
TURNS = B6 / "data/turns/data/*.parquet"                         # its company_check is used, not its text
PANEL = B6.parent / "bt/panel.npz"
SECM = B6 / "data/secmaster/data/identifiers/part-00000.parquet"
FILINGS = B6.parent / "hfdata/stock_sec_filing.parquet"
TICKERS = W / "raw/company_tickers.json"                       # from defeatbeta/yahoo-finance-data
PYS = W / "pysent/x/pysentiment2/static"                       # unpacked wheel pysentiment2 0.1.1

# ---------------------------------------------------------------- dictionary

def words_in(col):
    with open(PYS / "LM.csv", encoding="latin-1") as f:
        return {r["Word"] for r in csv.DictReader(f) if float(r[col] or 0) > 0}


POS, UNC, LIT = words_in("Positive"), words_in("Uncertainty"), words_in("Litigious")
NEG = words_in("Negative") - {"QUESTION", "QUESTIONS"}         # on a call these are routine, not bad news
STOP = {l.split("|")[0].strip().upper() for l in open(PYS / "Generic.txt", encoding="latin-1")}
GREETING = re.compile(r"\bgood (morning|afternoon|evening|day|night)\b", re.I)   # "good" is a positive word
WORD = re.compile(r"[A-Z]+(?:'[A-Z]+)?")
SENT = re.compile(r"(?<=[.!?])\s+")

_V = r"(comment|speculate|disclose|quantify|elaborate|get into|go into (?!recession|debt)|break|be specific|discuss|talk about|" \
     r"give (?:\w+ ){0,4}(?:guidance|numbers?|specifics?|details?|breakdown|split|forecasts?|color|outlook)|" \
     r"provide (?:\w+ ){0,4}(?:guidance|numbers?|specifics?|details?|breakdown|split|forecasts?|color|outlook)|" \
     r"share (?:\w+ ){0,4}(?:numbers?|specifics?|details?|that|this|those))\b"
NO_ANSWER = re.compile("|".join([
    r"\b(?:don't|do not|won't|will not|not going to|not gonna|can't|cannot|can not|couldn't|could not|don't think (?:we|i) (?:can|should|will|want to)|not able to|unable to|"
    r"not prepared to|not in a position to|not ready to|rather not|prefer not to|decline to|not at liberty to|"
    r"wouldn't want to|would not want to|don't want to|do not want to|not willing to)"
    r" (?:really |typically |usually |generally |normally |actually |ever |even |publicly |specifically |be able to |"
    r"want to |going to |necessarily |plan to |intend to ){0,2}" + _V,
    r"\btoo (?:early|soon) (?:for us |for me )?to (?:really |even )?(?:say|tell|call|know|comment|speculate|predict|give|quantify|judge|talk|put|provide|make)\b",
    r"\b(?:it's|it is|would be|be) (?:a little |a bit |very )?premature\b",
    r"\bno comment\b",
    r"\bnot something (?:that )?we(?:'re|'ve| are| have)? (?:\w+ ){0,2}(?:disclosed?|break|broken|talk|talked|discuss|discussed|shared?|comment|commented|give|quantify|provided?)\b",
    r"\b(?:haven't|have not|hasn't|has not|didn't|did not|never) (?:really |publicly |actually |specifically )?(?:disclosed?|broken? (?:that |it |this |those |them )?out|break (?:that |it |this |those |them )?out|quantif(?:y|ied)|commented|comment)\b",
    r"\b(?:don't|do not) have (?:that|those|the|an exact|a specific|exact|any) (?:\w+ ){0,3}(?:in front of|with me|handy|at hand|available|on me)\b",
    r"\b(?:get|circle|come) back to you\b",
    r"\b(?:take|follow up|handle|cover|do|discuss)(?: (?:that|this|it|those|you|with|one|maybe|up|the rest|separately|some of)){1,3} offline\b",
]))                                                             # matched on lower-case text

# ---------------------------------------------------------------- who speaks, and where the Q&A starts

OPERATOR = re.compile(r"^presentation$|^\W*(conference |call |event |unidentified |the )*(call )?(operator|coordinator|moderator)\b", re.I)
ROSTER = re.compile(r"^\W*(company|corporate|conference call|call|other)?\s*(executives?|analysts?|partic\w+|representatives|attendees)\W*$", re.I)
JUNK = re.compile(r"ai insights|transcript sponsor|copyright policy|disclaimer", re.I)
TITLE = re.compile(r"\b(chief|president|ceo|cfo|coo|cto|cio|chair\w*|officer|treasurer|controller|investor relations|ir|vp|svp|evp|"
                   r"vice|general counsel|secretary|founder|head of|general manager|managing partner)\b", re.I)
CUE = re.compile(r"question|q ?& ?a\b|operator instructions|\binstructions?\b|polling", re.I)
OPENING = re.compile(r"welcome|standing by|being recorded|listen.only", re.I)
CUE2 = re.compile(r"line of|comes? from|go to the line|next caller|first caller|next, we", re.I)
INTRO = re.compile(r"welcome to|listen.only|being recorded|(will|would) (be|follow|conduct|have|hold|open)[^.]{0,80}question|"
                   r"(after|following)[^.]{0,80}(remarks|presentation|comments)[^.]{0,80}question", re.I)
HANDOVER = re.compile(r"(open|take|begin|start|move|turn|go|ready|happy|pleased|glad)[^.?]{0,80}\b(questions?|q ?& ?a)\b", re.I)
GENERIC_A = re.compile(r"analyst|questioner|caller|shareholder|stockholder|attendee|investor\b(?! rel)", re.I)
GENERIC_M = re.compile(r"company representative|executive|corporate participant|company participant|management|company speaker|company rep", re.I)


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def split_label(label):
    """'Katy Huberty - Morgan Stanley' -> ('katy huberty', 'Morgan Stanley')"""
    p = re.split(r"\s+[-–—]+\s*|\s*[–—]+\s+|,\s+", label.strip(), maxsplit=1)
    return norm(p[0]), (p[1].strip() if len(p) > 1 else "")


def roles(paras):
    """paras: list of (speaker, text). Returns (list of turns (name, role, text), index of first Q&A turn or None, roles)."""
    roster, turns = {"m": "", "a": ""}, []
    for sp, tx in paras:
        sp, tx = (sp or "").strip(), (tx or "").replace("’", "'").replace("‘", "'")
        if ROSTER.match(sp) and len(turns) < 3:                 # the list of names at the top
            k = "a" if re.search("analyst|conference|call part|attendee", sp, re.I) else "m"
            roster[k] += " " + norm(tx) + " "
            continue
        if len(re.findall("[A-Za-z]{2,}", tx)) < 1 or JUNK.match(sp):    # empty lines and page furniture
            continue
        if turns and sp in ("", turns[-1][0]):                  # no label or same speaker: one turn (2026 files split by paragraph)
            turns[-1][2] += " " + tx
            continue
        turns.append([sp, "", tx])
    k = next((i for i in range(1, min(5, len(turns))) if OPERATOR.match(turns[i][0]) and OPENING.search(turns[i][2][:400])), 0)
    if not any(OPERATOR.match(t[0]) for t in turns[:k]):        # titles, lists of names or a legal notice before the operator's welcome
        turns = turns[k:]
    role, names, tail = {}, [], {}
    for t in turns:
        n, aff = split_label(re.sub(r"^\s*[QA]\s*[-–:]\s*", "", t[0]))
        names.append(n)
        tail.setdefault(n, aff)
        if n in role:
            continue
        last = n.split()[-1] if n else ""
        if OPERATOR.match(t[0]):
            role[n] = "operator"
        elif re.match(r"\s*Q\s*[-–:]", t[0]):
            role[n] = "analyst"
        elif re.match(r"\s*A\s*[-–:]", t[0]):
            role[n] = "management"
        elif GENERIC_M.search(t[0]):
            role[n] = "management"
        elif GENERIC_A.search(t[0]) and not TITLE.search(aff):
            role[n] = "analyst"
        elif n and len(n) > 4 and (n in roster["m"]) != (n in roster["a"]):
            role[n] = "management" if n in roster["m"] else "analyst"
        elif len(last) > 3 and (f" {last} " in roster["m"]) != (f" {last} " in roster["a"]):
            role[n] = "management" if f" {last} " in roster["m"] else "analyst"
        elif aff and TITLE.search(aff):
            role[n] = "management"
    sure = dict(role)                                           # evidence written in the transcript

    # Q&A start: the operator's first question cue after somebody else has spoken, or the first known analyst
    first = next((i for i, n in enumerate(names) if role.get(n) != "operator"), None)
    qa = None
    if first is not None:
        later = range(first + 1, len(turns))
        c1 = next((i for i in later if sure.get(names[i]) == "operator" and CUE.search(turns[i][2])
                   and not INTRO.search(turns[i][2][:700] if len(turns[i][2]) > 400 else "")), None)
        c0 = next((i for i in later if sure.get(names[i]) == "operator" and sure.get(names[i - 1]) != "operator"
                   and HANDOVER.search(turns[i - 1][2][-300:]) and not INTRO.search(turns[i - 1][2][-300:])), None)
        c2 = next((i for i in later if sure.get(names[i]) == "analyst"), None)
        found = [i for i in (c0, c1, c2) if i is not None]
        if c0 is None and c1 is None:                                          # no operator cue: also try the weaker signs
            c3 = next((i for i in later if sure.get(names[i]) == "operator" and CUE2.search(turns[i][2])), None)
            c4 = next((i + 1 for i in range(first, len(turns) - 1) if sure.get(names[i]) != "operator"
                       and HANDOVER.search(turns[i][2][-400:]) and not INTRO.search(turns[i][2][-400:])
                       and names[i + 1] not in names[:i + 1]), None)
            c5 = next((i for i in later if names[i] not in sure and names[i] not in names[:i] and "?" in turns[i][2][-250:]), None)
            found = [i for i in (c2, c3, c4, c5) if i is not None]
        qa = min(found) if found else None

    end = len(turns) if qa is None else qa
    for n in names[:end]:
        role.setdefault(n, "management")
    introduced = " ".join(" " + norm(t[2]) + " " for t, n in zip(turns[end:], names[end:]) if role.get(n) == "operator")
    for i in range(end, len(turns)):
        n = names[i]
        if n in role:
            continue
        last = n.split()[-1] if n else ""
        text = " ".join(t[2] for t, m in zip(turns[end:], names[end:]) if m == n)
        asks = text.count("?") / max(1, len(SENT.split(text)))
        if (len(last) > 2 and f" {last} " in introduced) or tail.get(n):
            role[n] = "analyst"
        elif i and role.get(names[i - 1]) == "operator" and asks > 0.1:
            role[n] = "analyst"                                 # first voice after the operator, and it asks
        else:
            role[n] = "analyst" if asks > 0.3 else "management"
    for t, n in zip(turns, names):
        t[0], t[1] = n, role[n]
    return turns, qa, role

# ---------------------------------------------------------------- numbers of one call

def count(texts):
    return collections.Counter(WORD.findall(GREETING.sub(" ", " ".join(texts)).upper()))


def hits(c, words):
    return sum(v for k, v in c.items() if k in words)


def tone(c, least):
    p, n = hits(c, POS), hits(c, NEG)
    return (p - n) / (p + n + 1) if sum(c.values()) >= least else np.nan


def analyze(paras):
    """All values of one call that need only this call, and the word counts of the prepared remarks."""
    turns, qa, role = roles(paras)
    end = len(turns) if qa is None else qa
    prep = [t[2] for t in turns[:end] if t[1] == "management"]
    ans = [t[2] for t in turns[end:] if t[1] == "management"]
    ask = [(t[0], t[2]) for t in turns[end:] if t[1] == "analyst"]
    runs, prev = [], None                                       # one answer = managers' words between two analyst turns
    for name, r, text in turns[end:]:
        if r == "management" and prev == "management" and runs:
            runs[-1] += " " + text
        elif r == "management" and prev == "analyst":
            runs.append(text)
        elif r == "management":
            r = None                                            # managers after the operator: hand-over, no answer
        prev = r
    lengths = [len(r.split()) for r in runs]
    keep = [(r, k) for r, k in zip(runs, lengths) if k >= 10 and not (k < 30 and re.search("next question|next caller", r, re.I))]
    cp, ca, cq = count(prep), count(ans), count([t for _, t in ask])
    cm = cp + ca
    nw = sum(cm.values())
    sents = [s for t in prep + ans for s in SENT.split(t) if len(s) > 15]
    return dict(
        tone_mgmt=tone(cp, 100), tone_answers=tone(ca, 100), tone_questions=tone(cq, 50),
        uncertainty=100 * hits(cm, UNC) / nw if nw >= 200 else np.nan,
        litigious=100 * hits(cm, LIT) / nw if nw >= 200 else np.nan,
        numbers_share=np.mean([bool(re.search(r"\d", s)) for s in sents]) if len(sents) >= 10 else np.nan,
        answer_length=float(np.median([k for _, k in keep])) if len(keep) >= 3 else np.nan,
        n_questions=float(sum("?" in t for _, t in ask)) if ask else np.nan,
        n_analysts=float(len({n for n, _ in ask})) if ask else np.nan,
        no_answer=np.mean([bool(NO_ANSWER.search(r.lower())) for r, _ in keep]) if len(keep) >= 3 else np.nan,
        w_oper=sum(len(t[2].split()) for t in turns if t[1] == "operator"),
        w_prep=sum(cp.values()), w_ans=sum(ca.values()), w_ask=sum(cq.values()), n_ans=len(keep), n_turns=len(turns),
        qa_turn=-1 if qa is None else qa,
    ), {k: v for k, v in cp.items() if k not in STOP and len(k) > 1}, turns, role


def cosine(a, b):
    if sum(a.values()) < 100 or sum(b.values()) < 100:
        return np.nan
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / np.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))

# ---------------------------------------------------------------- whose call is it

COMMON = set("""the inc corp co company group holdings holding ltd plc trust new american america first united general national
international global us usa of and energy financial bancorp bank health healthcare systems technologies technology resources
partners lp llc sa nv ag industries capital pacific southern northern western eastern advanced applied real estate properties
realty standard universal central home great royal public digital consolidated allied liberty
best air office china one black brown light vital bright foreign latin limited corporate banco brazilian direct dynamic cross cable
power water gold silver oil gas steel food foods retail media net web data cloud life care star sun sea north south east west green blue red white
old big green smart open world city park state federal federated community commercial consumer business service services products brands select
premier quality""".split())
LEGAL = {"inc", "corp", "co", "ltd", "plc", "de", "and", "the", "company", "corporation"}


def name_keys(name):
    """'DELTA AIR LINES, INC.' -> {'delta', 'deltaair'}: strings that show the company was named on the call."""
    w = [x for x in norm(name.replace("'", "").replace("&", " and ")).split() if x not in LEGAL]
    out = {w[0]} if w and len(w[0]) > 1 and (len(w) == 1 or w[0] not in COMMON) else set()
    if len(w) > 1:
        out.add("".join(w[:2]) if len(w) == 2 or len("".join(w[:2])) > 5 else "".join(w[:3]))      # B&G Foods: 'bgfoods'
    return out | ({w[1]} if len(w) > 1 and w[0] in ("banco", "bank", "grupo") else set())


def company_names():
    """symbol -> CIK (from its SEC filings, else today's ticker list, else the last filer that used the ticker), CIK -> name keys from every name it ever had."""
    c = duckdb.connect()
    c.execute("set threads=1; set memory_limit='2GB'")
    f = c.execute(f"select symbol, mode(cik) cik, mode(company_name) v from '{FILINGS}' group by 1").df()
    t = pd.DataFrame(json.load(open(TICKERS)).values())
    t["cik"] = t.cik_str.astype(str).str.zfill(10)
    h = c.execute(f"select value, arg_max(cik, valid_to) cik from '{SECM}' where kind = 'ticker' group by 1").df()
    cik = {**dict(zip(h.value, h.cik)), **dict(zip(t.ticker, t.cik)), **dict(zip(f.symbol, f.cik))}
    m = c.execute(f"select cik, value v from '{SECM}' where kind in ('name', 'former_name')").df()
    keys = collections.defaultdict(set)
    for k, v in [*zip(m.cik, m.v), *zip(f.cik, f.v), *zip(t.cik, t.title)]:
        keys[k] |= name_keys(v)
    return cik, keys


def named(text, keys):
    w = " " + norm(text.replace("'", "").replace("&", " ")).replace(" and ", " ") + " "
    z = w.replace(" ", "")
    return any(k in z if len(k) >= 6 else f" {k} " in w or f" {k}s " in w for k in keys)

# ---------------------------------------------------------------- step 1

def panel():
    z = np.load(PANEL, allow_pickle=True)
    return z["dates"].astype("datetime64[D]"), z["symbols"].astype(str), z["member"]


def calls_of(f, first, last):
    """Raw calls in rows first..last (200 rows per row group, sorted by symbol)."""
    for g in range(first // 200, last // 200 + 1):
        lo, hi = max(first - g * 200, 0), min(last - g * 200, 199)
        yield from f.read_row_group(g).slice(lo, hi - lo + 1).to_pylist()


def company(rows):
    """rows: raw calls of one symbol. Values of each call; comparisons only look back."""
    out, bags = [], []
    for r in sorted(rows, key=lambda r: (r["report_date"], r["fiscal_year"], r["fiscal_quarter"])):
        paras = [(p["speaker"], p["content"]) for p in r["transcripts"] or []]
        if not paras:
            continue
        v, bag, turns, _ = analyze(paras)
        d = np.datetime64(r["report_date"])
        ago = [(abs((d - e).astype(int) - 364), e, b) for e, b in bags if 320 <= (d - e).astype(int) <= 410]
        _, v["ago"], old = min(ago, key=lambda x: x[0]) if ago else (0, None, None)
        v["similarity"] = cosine(bag, old) if ago else np.nan
        v["sim_last"] = cosine(bag, bags[-1][1]) if bags else np.nan          # finds the same call filed twice
        v["head"] = " ".join(t[2][:600] for t in turns[:5])
        v["managers"] = "|".join(sorted({t[0] for t in turns if t[1] == "management" and len(t[2]) > 200}))
        bags = bags[-7:] + [(d, bag)]
        out.append(dict(symbol=r["symbol"], fy=r["fiscal_year"], fq=r["fiscal_quarter"], date=r["report_date"], **v))
    return out


def extract(k, n, size=20, step=1):
    f = pq.ParquetFile(RAW)
    _, sy, mem = panel()
    sym = pq.read_table(RAW, columns=["symbol"]).column(0).to_pandas()
    span = sym.groupby(sym).agg(lambda x: (x.index[0], x.index[-1]))
    todo = [s for s in sorted(set(sy[mem.any(0)])) if s in span.index]
    (W / "parts").mkdir(exist_ok=True)
    for i in range(0, len(todo), size)[::step]:
        out = W / f"parts/part_{i // size:03d}.parquet"
        if (i // size) % n != k or out.exists():
            continue
        rows = [v for s in todo[i:i + size] for v in company(list(calls_of(f, *span[s])))]
        pd.DataFrame(rows).to_parquet(out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        print(out.name, len(rows), flush=True)


# ---------------------------------------------------------------- step 2

VALUES = ["tone_mgmt", "tone_answers", "tone_questions", "tone_gap", "uncertainty", "litigious", "d_tone_mgmt", "d_tone_answers",
          "d_uncertainty", "similarity", "numbers_share", "answer_length", "n_questions", "n_analysts", "no_answer"]


def session_after_call(dates, day):
    """s for a call held on `day`: one session later than the last session on or before that day.
    Held on session t, at any hour: s = t+1, first trade at the open of t+2. Held on a Saturday: s = Monday, trade on Tuesday."""
    return np.searchsorted(dates, np.asarray(day, "datetime64[D]"), side="right")


# Columns whose price history belongs to another company than today's ticker holder. Settled by the price level at the time: AAL cost
# $4.77 in January 2010 (US Airways, not AMR), PLD $59.50 in April 2008 (AMB), JCI $47.90 in July 2016 (Tyco), DD rose 35% from January
# 2008 to June 2014 (Dow Chemical, not DuPont), B cost $33.50 in January 2008 (Barnes Group, not Barrick). Before the date only calls that
# match the name in ALIAS count. AA, BKR and PARA are the opposite: the review calls the old owner "another company", the price is its own.
OTHER_BEFORE = {"AAL": "2013-12-09", "PLD": "2011-06-03", "JCI": "2016-09-06", "DD": "2017-09-01", "B": "2025-05-09"}
SAME_SHARE = {"AA": "2016-11-01", "BKR": "2017-07-03", "PARA": "2025-08-07"}
# Names used on calls that the SEC names do not show: old names of the same share, brands, names with figures.
ALIAS = {"AA": r"Alcoa", "AAL": r"US Airways", "B": r"Barnes Group", "BKR": r"Baker Hughes", "DD": r"Dow Chemical", "JCI": r"Tyco",
         "PARA": r"CBS|Viacom|Paramount", "PLD": r"AMB Property",
         "AI": r"C3", "ANGI": r"Angie.?s List", "ASR": r"ASUR|del Sureste", "ASRT": r"Depomed", "AXIA": r"Ele[ck]?trobr", "BTG": r"B2 ?Gold",
         "CADE": r"BancorpSouth", "CART": r"Instacart", "CIB": r"Bancolombia", "CIG": r"Cemig", "DINO": r"Holly", "DXC": r"Computer Sciences|CSC",
         "EGHT": r"8 ?x ?8", "ELF": r"e\.?l\.?f\.?", "EONGY": r"E\.? ?ON", "FERG": r"Wolseley", "FFIV": r"F5", "UVV": r"Universal Corp",
         "CM": r"CIBC", "FMCC": r"Freddie Mac", "FMX": r"FEMSA", "FNMA": r"Fannie Mae", "FTI": r"FMC Technologies", "GEG": r"Openwave|Unwired Planet",
         "GOOG": r"Google", "GOOGL": r"Google", "GREE": r"Support\.com", "KEP": r"KEPCO|Korea Electric", "LRN": r"K12", "LSAK": r"Net ?1",
         "MATV": r"SWM", "NCTY": r"The ?9", "NTTYY": r"NTT", "NWG": r"RBS|Royal Bank of Scotland", "OZK": r"Bank of the Ozarks", "PAC": r"GAP\b",
         "PHG": r"Philips", "PSKY": r"CBS|Viacom|Paramount", "QBTS": r"D.?Wave", "QD": r"Qudian", "QDEL": r"Quidel", "RGP": r"Resources Global",
         "RY": r"RBC", "SBS": r"SABESP", "SID": r"CSN", "SNT": r"Magal", "TD": r"TD Bank", "TLK": r"Telkom", "TSM": r"TSMC"}


def own_call(d, use_turns=True):
    """Is this a call of the company behind the price column? The source files many calls of bought or unrelated companies under a ticker.
    1. S&P 500 calls: the verdict in data/turns (company_check). 2. Else the opening must name the company or its ticker,
    3. or a manager must also have spoken on an accepted call in the 400 days before."""
    cik, keys = company_names()
    t = duckdb.connect().execute(f"select symbol, date[:10] date, company_check v from '{TURNS}'").df()
    verdict = {(s, x): v not in ("not_this_company", "ticker_reused") for s, x, v in zip(t.symbol, t.date, t.v)} if use_turns else {}
    ok, past = [], {}
    for s, x, head, who in zip(d.symbol, d.date, d["head"], d.managers):
        alias = bool(s in ALIAS and re.search(rf"\b(?:{ALIAS[s]})", head, re.I))
        day, who = np.datetime64(x), set(who.split("|")) - {""}
        seen = past.setdefault(s, [])
        known = any((day - e).astype(int) <= 400 and who & w for e, w in seen)
        if x < OTHER_BEFORE.get(s, "") or x < SAME_SHARE.get(s, ""):
            v = alias or known
        elif (s, x) in verdict:
            v = verdict[s, x]
        else:
            v = alias or named(head, keys[cik.get(s, "")]) or bool(len(s) > 2 and re.search(rf"\b{re.escape(s)}\b", head)) or known
        if v:
            seen.append((day, who))
        ok.append(v)
    return np.array(ok)


def finish(d):
    """Calls of whole companies -> final rows. Uses only this and earlier calls."""
    dates, sy, mem = panel()
    d = d.sort_values(["symbol", "date", "fy", "fq"], kind="stable").reset_index(drop=True)
    d["day"] = pd.to_datetime(d.date)
    d["own"] = own_call(d)
    gap = d.groupby("symbol").day.diff().dt.days
    d["again"] = ((gap <= 5) & (d.sim_last > 0.9)).shift(-1, fill_value=False)      # same call filed twice: the later date counts
    words = d.w_prep + d.w_ans + d.w_ask + d.w_oper
    d["unsplit"] = (d.w_oper > 0.25 * words) | ((d.qa_turn < 0) & (d.w_prep > 5000)) | (words < 500)
    d = d[d.own & ~d.again & ~d.unsplit].copy()
    d["s"] = session_after_call(dates, d.day.to_numpy())
    d["words"] = words
    d = d.sort_values(["symbol", "s", "words"]).drop_duplicates(["symbol", "s"], keep="last").sort_values(["symbol", "day"])

    d.loc[d.w_prep < 400, ["tone_mgmt", "similarity"]] = np.nan                     # only the legal notice was read out
    d["tone_gap"] = d.tone_answers - d.tone_mgmt
    full = d.w_prep >= 400
    have = set(zip(d.symbol[full], d.day[full]))
    d.loc[[k not in have for k in zip(d.symbol, pd.to_datetime(d.ago))], "similarity"] = np.nan
    g = d.groupby("symbol")
    for v in ("tone_mgmt", "tone_answers", "uncertainty"):                          # against the last four calls, at most 550 days old
        last4 = pd.concat([g[v].shift(k).where((d.day - g.day.shift(k)).dt.days <= 550) for k in (1, 2, 3, 4)], axis=1)
        d["d_" + v] = d[v] - last4.mean(axis=1).where(last4.notna().sum(axis=1) >= 2)

    col = {s: i for i, s in enumerate(sy)}
    d["n"] = d.symbol.map(col)
    d = d[d.n.notna() & (d.s < len(dates))]
    d["n"] = d.n.astype(int)
    d = d[mem[d.s, d.n]]
    return d[["n", "symbol", "s", "date", *VALUES]].sort_values(["s", "n"]).reset_index(drop=True)


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(int(sys.argv[2]), int(sys.argv[3]))
    else:
        d = finish(pd.concat([pd.read_parquet(f) for f in sorted((W / "parts").glob("*.parquet"))], ignore_index=True))
        d = d[["n", "symbol", "s", *VALUES]]
        d = d.astype({v: "float32" for v in VALUES} | {"n": "int32", "s": "int32"})
        d.to_parquet(B6 / "features/calls.parquet", index=False)
        print(len(d), d.symbol.nunique())
