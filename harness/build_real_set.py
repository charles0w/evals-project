#!/usr/bin/env python3
"""
build_real_set.py — turn the bot's real rationales into an evaluation set.

golden_signals.jsonl was written and labeled by an AI model. This builds the
real counterpart: every rationale the ai-trading-bot analyst (claude-sonnet-4-6)
logged, next to the data that model was looking at, with the labels left empty
for a person to fill in. The bot logs a rationale only when it leans up or down,
so "flat" calls are missing: this set cannot say how good those are.

    # rebuild real_rationales.jsonl, then the label sheet
    python harness/build_real_set.py --bt-dir DIR --bot-repo ../ai-trading-bot
    # just the label sheet, from the existing jsonl
    python harness/build_real_set.py
    # write a person's labels back
    python harness/build_real_set.py --merge labels.jsonl

NEEDS NUMPY AND PANDAS (plus pyarrow) for the rebuild only. The label sheet and
--merge are standard library, so labeling works on any machine.

--bt-dir holds panel.npz (dates, symbols, C, H) and events.parquet, built from
the defeatbeta/yahoo-finance-data snapshot named in research/PROTOCOL.md. They
are too large for this repo.

The bot did not save its feature vector, so it is rebuilt here with the formulas
in the bot's atb/features.py. What is exact and what is not:
  - spot is exact: the bot logged it as entry_ref.
  - Price features use closes up to the prior session plus spot as today's
    close, because the bot saw a half-finished bar for the current day.
  - Option features come from the one snapshot the bot saves per day. It can
    pull quotes more than once, so they may be a tick off: on 8 of the 33 rows
    with option data, the snapshot's own spot is not the logged one.
  - When spot is still the close a move is measured from, the bot gives null or
    a tiny number, depending on its feed. Those moves are shown as 0.00%.
  - SUE, VIX and peer surprise were never saved. They are listed as not
    reconstructable, never guessed. The one exception is SUE for a rationale
    whose combined prediction logged it.
"""
import argparse
import json
import math
import os
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL_SET = HERE / "real_rationales.jsonl"
SHEET = HERE / "label_sheet.html"

LABEL_FIELDS = ("human_score", "human_pass", "label_source", "failure_mode", "note")
OPTION_FIELDS = ("atm_iv", "iv_rank", "spread_pct", "open_interest")
# The names golden_signals.jsonl uses, minus three it uses once each
# (no_reasoning, fabricated_date, degenerate), plus wrong_reasoning and other.
FAILURE_MODES = [
    ("contradicts_data", "Contradicts the data"),
    ("hallucinated_number", "Invented number"),
    ("wrong_reasoning", "Wrong reasoning"),
    ("self_contradiction", "Contradicts itself"),
    ("overconfident", "Overconfident"),
    ("incomplete", "Left something out"),
    ("unverifiable_claim", "Cannot be verified"),
    ("other", "Other"),
]


def read_jsonl(path):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")   # -sig: some editors add a BOM
    except (OSError, UnicodeDecodeError) as e:
        raise SystemExit(f"cannot read {path}: {e}")
    rows = []
    # Not splitlines(): it also breaks on U+2028 and U+0085, which JSON allows inside a note.
    for num, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path} line {num} is not valid JSON: {e}")
        if not isinstance(row, dict):
            raise SystemExit(f"{path} line {num} is not a JSON object")
        rows.append(row)
    return rows


def write_text(path, text):
    """Write through a temp file, so a crash cannot leave half a label set."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path, rows):
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# ---------- the bot's formulas (atb/features.py) ----------

def momentum(closes, lookback, skip=21):
    if len(closes) < lookback + skip + 1:
        return None
    return closes[-(skip + 1)] / closes[-(lookback + skip + 1)] - 1


def realized_vol(closes, window=20):
    if len(closes) < window + 1:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(len(closes) - window, len(closes))]
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)) * math.sqrt(252)


def iv_rank(snapshots, symbol, day, iv, min_obs=10):
    """Share of this symbol's earlier saved IVs at or below today's, 0 to 100."""
    past = [s["atm_iv"] for s in snapshots if s["symbol"] == symbol and s["date"] < day]
    if len(past) < min_obs:
        return None
    return 100.0 * sum(1 for x in past if x <= iv) / len(past)


# ---------- rebuild ----------

def load_market(bt_dir, symbols):
    """Closes, highs and earnings dates for just the symbols we need."""
    import numpy as np
    import pandas as pd
    panel = np.load(Path(bt_dir) / "panel.npz")
    names = list(panel["symbols"])
    cols = [names.index(s) for s in symbols]
    days = [d.item() for d in panel["dates"]]
    closes, highs = panel["C"][:, cols], panel["H"][:, cols]
    prices = {}
    for j, s in enumerate(symbols):
        prices[s] = [(d, float(c), float(h)) for d, c, h in zip(days, closes[:, j], highs[:, j])
                     if np.isfinite(c) and c > 0]
    ev = pd.read_parquet(Path(bt_dir) / "events.parquet", columns=["symbol", "d"])
    ev = ev[ev["symbol"].isin(symbols)]
    earnings = {s: sorted(d.date() for d in g["d"]) for s, g in ev.groupby("symbol")}
    return prices, earnings


def rebuild_features(pred, prices, earnings, snapshots):
    """The feature vector the model saw, as (features, facts for the text)."""
    symbol, spot = pred["symbol"], float(pred["entry_ref"])
    day = date.fromisoformat(pred["date"])
    bars = [b for b in prices[symbol] if b[0] < day and (day - b[0]).days <= 500]
    is_session = any(b[0] == day for b in prices[symbol])
    # Spot equal to the prior close, to the cent, means no trade had printed yet.
    preopen = is_session and abs(bars[-1][1] - spot) < 0.005
    if is_session and not preopen:
        bars.append((day, spot, spot))
    closes = [b[1] for b in bars]

    f = dict.fromkeys(("spot", "days_since_earnings", "post_earnings_return", "gap_day1",
                       "drift_since_day1", "mom_12_1", "mom_6_1", "pct_from_52w_high",
                       "realized_vol_20d") + OPTION_FIELDS
                      + ("sue", "vix", "vix_5d_change", "peer_surprise_pct"))
    f["spot"] = spot
    f["mom_12_1"], f["mom_6_1"] = momentum(closes, 252), momentum(closes, 126)
    f["pct_from_52w_high"] = spot / max([spot] + [b[2] for b in bars[-252:]]) - 1
    f["realized_vol_20d"] = realized_vol(closes)

    earned = max(d for d in earnings[symbol] if d <= day)
    f["days_since_earnings"] = (day - earned).days
    base = next(i for i, b in enumerate(bars) if b[0] >= earned)
    f["post_earnings_return"] = spot / closes[base] - 1
    if base + 1 < len(bars):
        f["gap_day1"] = closes[base + 1] / closes[base] - 1
        f["drift_since_day1"] = spot / closes[base + 1] - 1

    snap = next((s for s in snapshots if s["symbol"] == symbol and s["date"] == pred["date"]), None)
    if snap and not preopen:
        f["atm_iv"], f["spread_pct"] = snap["atm_iv"], snap["spread_pct"]
        f["open_interest"] = snap["oi"]
        f["iv_rank"] = iv_rank(snapshots, symbol, pred["date"], snap["atm_iv"])
    f = {k: round(v, 6) if isinstance(v, float) else v for k, v in f.items()}
    return f, {"earned": earned, "preopen": preopen}


def describe(pred, f, facts):
    """The feature vector as "Label (bot_name): value" lines. The label sheet
    and the judge both get exactly this text."""
    def pct(v, signed=True):
        return "none" if v is None else f"{v * 100:{'+' if signed else ''}.2f}%"

    # The bot logs 0 or null when spot is still the close it measures from.
    def move(v):
        return pct(v) if v is None or abs(v) > 5e-5 else "0.00%, no later price yet"

    lines = [
        f"Stock and date: {pred['symbol']}, {pred['date']}",
        f"Price (spot): ${f['spot']:,.2f}",
        f"Last earnings report: {facts['earned']}",
        f"Days since earnings (days_since_earnings): {f['days_since_earnings']}",
        f"Return since earnings (post_earnings_return): {move(f['post_earnings_return'])}",
        f"First session after earnings (gap_day1): {pct(f['gap_day1'])}",
        f"Move since that session (drift_since_day1): {move(f['drift_since_day1'])}",
        f"12-month momentum, latest month skipped (mom_12_1): {pct(f['mom_12_1'])}",
        f"6-month momentum, latest month skipped (mom_6_1): {pct(f['mom_6_1'])}",
        f"Distance from 52-week high (pct_from_52w_high): {pct(f['pct_from_52w_high'])}",
        f"Realized volatility, 20 days (realized_vol_20d): {pct(f['realized_vol_20d'], False)}",
    ]
    if f["atm_iv"] is None:
        why = ("The price equals the prior close, so the run was before the open, "
               "when the bot drops option quotes." if facts["preopen"] else "No snapshot was saved.")
        lines.append(f"Option data (atm_iv, iv_rank, option_spread_pct, atm_open_interest): none. {why}")
    else:
        rank = ("none, under 10 earlier snapshots" if f["iv_rank"] is None
                else f"{f['iv_rank']:.1f} out of 100")
        oi = "none" if f["open_interest"] is None else f"{f['open_interest']:,}"
        lines += [
            f"Implied volatility, at the money (atm_iv): {pct(f['atm_iv'], False)}",
            f"Implied volatility rank (iv_rank): {rank}",
            f"Option bid-ask spread (option_spread_pct): {f['spread_pct']:.2f}%",
            f"Open interest (atm_open_interest): {oi}",
            ("About the option figures: They come from the one snapshot saved that day. "
             "The bot may have read a slightly different quote."),
        ]
    lost = "VIX, VIX 5-day change, peer surprise"
    if f["sue"] is None:
        lost = "SUE (earnings surprise), " + lost
    else:
        lines.append(f"Earnings surprise (sue): {f['sue']:.2f}, logged by the bot")
    lines.append(f"Not reconstructable: {lost}. The model was given these but the values "
                 "were not saved, so claims about them cannot be checked here.")
    return "\n".join(lines)


def carry_labels(rows, old_rows):
    """Copy a person's labels from the previous file onto a rebuild, or refuse.
    A rebuild must never cost anyone their labels."""
    new = {r["id"]: r for r in rows}
    for old in old_rows:
        if old.get("label_source") != "human":
            continue
        row = new.get(old["id"])
        if row is None:
            raise SystemExit(f"{old['id']} has a human label but is not in the rebuild: nothing was written")
        row.update({k: old[k] for k in LABEL_FIELDS})
        if any(row[k] != old[k] for k in ("signal", "market_data", "rationale")):
            print(f"warning: {old['id']} reads differently than when it was labeled. Check that label.")


def build(bt_dir, bot_repo, old_rows=()):
    data = Path(bot_repo) / "data"
    preds = [p for p in read_jsonl(data / "predictions.jsonl")
             if (p.get("meta") or {}).get("component") in ("llm", "combined")]
    snapshots = read_jsonl(data / "chain_snapshots.jsonl")
    prices, earnings = load_market(bt_dir, sorted({p["symbol"] for p in preds}))
    # The combined prediction logs three inputs. Use SUE, and test the rebuild on the rest.
    logged = {(p["date"], p["symbol"], p["rationale"]): p["meta"]
              for p in preds if p["meta"]["component"] == "combined"}
    # Only the llm rows name their model. The combined row repeats an llm row's text.
    models = {(p["date"], p["symbol"], p["rationale"]): p["meta"].get("model")
              for p in preds if p["meta"]["component"] == "llm"}

    rows, first_with = [], {}
    for p in preds:
        f, facts = rebuild_features(p, prices, earnings, snapshots)
        meta = logged.get((p["date"], p["symbol"], p["rationale"]))
        if meta:
            f["sue"] = round(meta["sue"], 6)
            assert f["days_since_earnings"] == meta["days_since_earnings"], p["id"]
            assert abs(f["post_earnings_return"] - meta["post_earnings_return"]) < 1e-4, p["id"]
        key = (p["date"], p["symbol"], p["rationale"])
        row = {
            "id": p["id"],
            "signal": f"{p['symbol']}: lean {p['direction']}, conviction {p['conviction']:.2f}",
            "market_data": describe(p, f, facts),
            "rationale": p["rationale"],
            "human_score": None, "human_pass": None, "label_source": "unlabeled",
            "failure_mode": None, "note": "",
            "rationale_model": models.get(key),
            "duplicate_of": first_with.get(key),
            "features": f,
            "outcome_hidden_until_labeled": {
                k: p[k] for k in ("status", "correct", "return_pct", "entry_ref", "exit_ref",
                                  "horizon_days", "graded_date")},
        }
        first_with.setdefault(key, p["id"])
        rows.append(row)
    carry_labels(rows, old_rows)
    return rows


# ---------- labels ----------

def merge(rows, labels):
    """Copy a person's labels onto matching rows. Returns (labeled, changed).

    A row that repeats another row's text takes the same label, because the
    sheet shows that text once. Count such rows once: see duplicate_of.
    """
    ids = {r["id"] for r in rows}
    modes = [None, "none"] + [name for name, _ in FAILURE_MODES]
    changed = 0
    for lab in labels:
        rid, score = lab.get("id"), lab.get("human_score")
        if rid not in ids:
            raise SystemExit(f"label for unknown id {rid!r}: nothing was written")
        if lab.get("label_source") != "human":
            raise SystemExit(f"{rid}: label_source must be 'human': nothing was written")
        # A missing verdict is not an "unsure", and in Python 1 == True.
        if not isinstance(lab.get("human_pass", "missing"), (bool, type(None))):
            raise SystemExit(f"{rid}: human_pass must be true, false or null: nothing was written")
        if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))
                                  or not 0 <= score <= 1):
            raise SystemExit(f"{rid}: human_score must be a number from 0 to 1, or null: nothing was written")
        if lab.get("failure_mode") not in modes:
            raise SystemExit(f"{rid}: unknown failure_mode {lab['failure_mode']!r}: nothing was written")
        # Half an emoji cannot be saved as UTF-8. Losing it beats losing the label.
        note = str(lab.get("note") or "").encode("utf-8", "replace").decode("utf-8")
        for row in rows:
            if rid not in (row["id"], row.get("duplicate_of")):
                continue
            new = {"human_score": score, "human_pass": lab["human_pass"],
                   "label_source": "human", "failure_mode": lab.get("failure_mode"),
                   "note": note}
            if row["label_source"] == "human" and any(row[k] != new[k] for k in new):
                changed += 1
            row.update(new)
    return sum(1 for r in rows if r["label_source"] == "human"), changed


# ---------- label sheet ----------

def sheet_html(rows):
    """One self-contained page. Outcomes, features and any score stay out of it:
    knowing how the trade ended would color the label."""
    # File order is by date, so a later case can never hint at how an earlier
    # one turned out before it has been labeled.
    cases = [{k: r[k] for k in ("id", "signal", "market_data", "rationale")}
             for r in rows if not r.get("duplicate_of")]

    def embed(obj):     # "<" is the only way out of a script block
        return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")
    return SHEET_TEMPLATE.replace("__MODES__", embed(FAILURE_MODES)).replace("__CASES__", embed(cases))


SHEET_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Label real rationales</title>
<!-- Generated by build_real_set.py. Edit the template there, not this file. -->
<style>
:root {
  --bg: #f4f5f7; --card: #fff; --text: #1b1f24; --soft: #57606a; --line: #d5dae0;
  --accent: #0b57c2; --on-accent: #fff;
  --pass: #17703a; --fail: #b3261e; --unsure: #7a5200;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111418; --card: #1a1f25; --text: #e8ebef; --soft: #a3adb8; --line: #363e48;
    --accent: #8ab8ff; --on-accent: #10141a;
    --pass: #7fd69b; --fail: #ff9d94; --unsure: #f0c266;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 17px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
button, textarea { font: inherit; color: inherit; }
button { min-height: 44px; min-width: 44px; padding: 8px 14px; border: 1px solid var(--line);
  border-radius: 8px; background: var(--card); cursor: pointer; touch-action: manipulation; }
button:disabled { opacity: .45; cursor: default; }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[hidden] { display: none !important; }

header { position: sticky; top: 0; z-index: 2; background: var(--card);
  border-bottom: 1px solid var(--line); padding: 8px max(16px, env(safe-area-inset-left)) 0; }
.bar { max-width: 64rem; margin: 0 auto; display: flex; align-items: center; gap: 12px; }
.where { flex: 1; line-height: 1.3; }
.where strong { display: block; }
.where span { color: var(--soft); font-size: 15px; }
progress { display: block; width: 100%; max-width: 64rem; height: 4px; margin: 8px auto 0;
  border: 0; background: var(--line); accent-color: var(--accent); -webkit-appearance: none; appearance: none; }
progress::-webkit-progress-bar { background: var(--line); }
progress::-webkit-progress-value { background: var(--accent); }
progress::-moz-progress-bar { background: var(--accent); }

main { max-width: 64rem; margin: 0 auto; padding: 16px 16px 24px; }
h1 { font-size: 21px; line-height: 1.25; margin: 0 0 4px; text-wrap: balance; }
h1:focus { outline: none; }
h2 { font-size: 15px; font-weight: 600; color: var(--soft); margin: 0 0 8px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; margin: 0 0 16px; }
.card p { margin: 0; overflow-wrap: anywhere; }
details { margin: 0 0 16px; }
summary { min-height: 44px; display: flex; align-items: center; color: var(--accent); cursor: pointer; }
summary::-webkit-details-marker { display: none; }
summary::before { content: "+"; width: 1.2em; font-weight: 600; }
details[open] summary::before { content: "\2212"; }
details ul { margin: 0; padding-left: 20px; }
dl { margin: 0; }
.row { display: grid; grid-template-columns: 1fr auto; gap: 2px 16px; padding: 7px 0;
  border-top: 1px solid var(--line); }
.row:first-child { border-top: 0; padding-top: 0; }
dt small { display: block; color: var(--soft); font-size: 13px; line-height: 1.3; overflow-wrap: anywhere; }
dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; max-width: 11rem; }
.row.wide { grid-template-columns: 1fr; }
.row.wide dd { text-align: left; font-weight: 400; max-width: none; color: var(--soft); font-size: 15px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.chips button[aria-pressed=true] { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
label { display: block; font-size: 15px; font-weight: 600; color: var(--soft); margin-bottom: 6px; }
textarea { width: 100%; min-height: 76px; padding: 10px; border: 1px solid var(--line);
  border-radius: 8px; background: var(--bg); resize: vertical; }
#out { min-height: 180px; margin-top: 12px; font: 13px/1.5 ui-monospace, Menlo, Consolas, monospace; }
.todo { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
#export, #copy { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
code { font: 14px ui-monospace, Menlo, Consolas, monospace; overflow-wrap: anywhere; }
.keep { white-space: nowrap; }
.warn { color: var(--fail); font-size: 15px; margin: 0 0 12px; }

footer { position: sticky; bottom: 0; z-index: 2; background: var(--card); border-top: 1px solid var(--line);
  padding: 8px 16px max(8px, env(safe-area-inset-bottom)); }
.verdicts, .nav { max-width: 40rem; margin: 0 auto; display: grid; gap: 8px; }
.verdicts { grid-template-columns: repeat(3, 1fr); margin-bottom: 8px; }
.nav { grid-template-columns: 1fr 1fr; }
.verdicts button { min-height: 48px; font-weight: 600; border-width: 2px; }
.verdicts [data-v=pass] { color: var(--pass); }
.verdicts [data-v=fail] { color: var(--fail); }
.verdicts [data-v=unsure] { color: var(--unsure); }
.verdicts [aria-pressed=true] { color: var(--card); }
.verdicts [data-v=pass][aria-pressed=true] { background: var(--pass); border-color: var(--pass); }
.verdicts [data-v=fail][aria-pressed=true] { background: var(--fail); border-color: var(--fail); }
.verdicts [data-v=unsure][aria-pressed=true] { background: var(--unsure); border-color: var(--unsure); }

@media (min-width: 900px) {
  .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }
}
</style>
</head>
<body>
<header>
  <div class="bar">
    <div class="where"><strong id="where"></strong><span id="count"></span></div>
    <button id="export" type="button">Export</button>
  </div>
  <progress id="progress" value="0" max="1" aria-label="Cases labeled"></progress>
</header>

<main>
  <p class="warn" id="nosave" hidden>This browser is not saving your labels. Export before you close the page.</p>

  <section id="case">
    <h1 id="signal" tabindex="-1"></h1>
    <details id="help">
      <summary>How to judge</summary>
      <ul>
        <li>Pass: the numbers match the data, the reasoning follows from them, and the confidence fits.</li>
        <li>Fail: a number or the reasoning is wrong in a way that matters.</li>
        <li>Unsure: you cannot tell.</li>
        <li>SUE, VIX and peer numbers were not saved. Do not fail a case only because you cannot check those.</li>
        <li>Judge the writing, not the trade. How it turned out is hidden on purpose.</li>
      </ul>
    </details>
    <div class="pair">
      <div class="card"><h2>What the model wrote</h2><p id="rationale"></p></div>
      <div class="card"><h2>The data it was given (rebuilt)</h2><dl id="data"></dl></div>
    </div>
    <div class="card">
      <h2 id="modes-title">Main problem (optional)</h2>
      <div class="chips" id="modes" role="group" aria-labelledby="modes-title"></div>
      <label for="note">Note (optional)</label>
      <textarea id="note" autocomplete="off"></textarea>
    </div>
  </section>

  <section id="end" hidden>
    <h1 id="end-title" tabindex="-1" style="margin-bottom:12px">Export your labels</h1>
    <div class="card">
      <p id="tally"></p>
      <div class="todo" id="todo"></div>
    </div>
    <div class="card">
      <p>Save this text as <code>labels.jsonl</code>, then run
        <code>python harness/build_real_set.py <span class="keep">--merge labels.jsonl</span></code></p>
      <textarea id="out" readonly aria-label="Labels as JSONL"></textarea>
      <p style="margin-top:12px"><button id="copy" type="button">Copy labels</button>
        <span id="copied" role="status"></span></p>
    </div>
  </section>
</main>

<footer>
  <div class="verdicts" id="verdicts" role="group" aria-label="Your verdict">
    <button type="button" data-v="pass" aria-pressed="false">Pass</button>
    <button type="button" data-v="fail" aria-pressed="false">Fail</button>
    <button type="button" data-v="unsure" aria-pressed="false">Unsure</button>
  </div>
  <div class="nav">
    <button id="back" type="button">Back</button>
    <button id="next" type="button">Next</button>
  </div>
</footer>

<script type="application/json" id="cases-json">__CASES__</script>
<script type="application/json" id="modes-json">__MODES__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const cases = JSON.parse($("cases-json").textContent);
const modes = JSON.parse($("modes-json").textContent);
const KEY = "real-rationale-labels-v1";
let state = {at: 0, labels: {}};      // labels: id -> {v, mode, note}; at === cases.length is the export page

try {
  const saved = JSON.parse(localStorage.getItem(KEY));
  if (saved && typeof saved.labels === "object" && saved.labels) {
    state = {at: Math.min(Math.max(saved.at | 0, 0), cases.length), labels: saved.labels};
  }
} catch (e) { /* no storage, or old data we cannot read: start empty */ }

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); $("nosave").hidden = true; }
  catch (e) { $("nosave").hidden = false; }
}
const labelOf = c => Object.assign({v: null, mode: null, note: ""}, state.labels[c.id]);
const done = () => cases.filter(c => labelOf(c).v);

// All text goes in through textContent, so nothing in the data can become markup.
function el(tag, text) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  return e;
}

function showRationale(text) {
  // Bold every number so it is quick to find in the data. All of them, whatever their truth.
  $("rationale").replaceChildren(...text.split(/([~+\-]*\$?\d[\d,]*(?:\.\d+)?%?)/).map((part, i) =>
    i % 2 ? el("strong", part) : document.createTextNode(part)));
}

function showData(text) {
  $("data").replaceChildren(...text.split("\n").map(line => {
    const cut = line.indexOf(": ");
    const name = line.slice(0, cut), value = line.slice(cut + 2);
    const m = name.match(/^(.*) \(([^)]*)\)$/);
    const row = el("div"), dt = el("dt", m ? m[1] : name);
    row.className = value.length > 22 ? "row wide" : "row";
    if (m) dt.append(el("small", m[2]));
    row.append(dt, el("dd", value));
    return row;
  }));
}

function paintVerdict() {
  const l = labelOf(cases[state.at]);
  for (const b of $("verdicts").children) b.setAttribute("aria-pressed", b.dataset.v === l.v);
  for (const b of $("modes").children) b.setAttribute("aria-pressed", b.dataset.mode === l.mode);
  paintCount();
}
function paintCount() {
  const n = done().length;
  $("count").textContent = n + " labeled";
  $("progress").max = cases.length;
  $("progress").value = n;
}

function toJsonl() {
  return done().map(c => {
    const l = labelOf(c);
    // The score only restates the button. It is not a separate judgment.
    const pass = {pass: true, fail: false, unsure: null}[l.v];
    const score = {pass: 1, fail: 0, unsure: 0.5}[l.v];
    return JSON.stringify({id: c.id, human_pass: pass, human_score: score,
      failure_mode: l.mode || (l.v === "pass" ? "none" : null), note: l.note.trim(), label_source: "human"});
  }).join("\n");
}

function render(moveFocus) {
  const atEnd = state.at >= cases.length;
  $("case").hidden = atEnd;
  $("end").hidden = !atEnd;
  $("verdicts").hidden = atEnd;
  $("back").disabled = state.at === 0;
  $("next").disabled = atEnd;
  $("copied").textContent = "";
  paintCount();
  if (atEnd) {
    const n = v => cases.filter(c => labelOf(c).v === v).length;
    const left = cases.map((c, i) => i).filter(i => !labelOf(cases[i]).v);
    $("where").textContent = "Export";
    $("tally").textContent = n("pass") + " pass, " + n("fail") + " fail, " + n("unsure") + " unsure. " +
      (left.length ? left.length + " not labeled yet. Tap a number to go there." : "All cases are labeled.");
    $("todo").replaceChildren(...left.map(i => {
      const b = el("button", String(i + 1));
      b.type = "button";
      b.setAttribute("aria-label", "Go to case " + (i + 1));
      b.onclick = () => go(i);
      return b;
    }));
    $("out").value = toJsonl();
    $("copy").disabled = !done().length;
  } else {
    const c = cases[state.at];
    $("where").textContent = "Case " + (state.at + 1) + " of " + cases.length;
    $("signal").textContent = c.signal;
    showRationale(c.rationale);
    showData(c.market_data);
    $("note").value = labelOf(c).note;
    paintVerdict();
  }
  if (moveFocus) { window.scrollTo(0, 0); $(atEnd ? "end-title" : "signal").focus({preventScroll: true}); }
}

function go(i) { state.at = Math.min(Math.max(i, 0), cases.length); save(); render(true); }
function edit(change) {
  const c = cases[state.at];
  state.labels[c.id] = Object.assign({}, labelOf(c), change);
  save();
}

for (const b of $("verdicts").children) b.onclick = () => {
  edit({v: labelOf(cases[state.at]).v === b.dataset.v ? null : b.dataset.v});
  paintVerdict();
};
for (const [mode, name] of modes) {
  const b = el("button", name);
  b.type = "button";
  b.dataset.mode = mode;
  b.onclick = () => { edit({mode: labelOf(cases[state.at]).mode === mode ? null : mode}); paintVerdict(); };
  $("modes").append(b);
}
$("note").oninput = e => edit({note: e.target.value});
$("back").onclick = () => go(state.at - 1);
$("next").onclick = () => go(state.at + 1);
$("export").onclick = () => go(cases.length);

$("copy").onclick = async () => {
  let ok = false;
  try { await navigator.clipboard.writeText($("out").value); ok = true; }
  catch (e) {     // a page opened from a file may not be allowed to use the clipboard
    $("out").select();
    try { ok = document.execCommand("copy"); } catch (e2) { /* told below */ }
  }
  const n = done().length;
  $("copied").textContent = ok ? "Copied " + n + (n === 1 ? " label." : " labels.")
                               : "Could not copy. Select the text above and copy it by hand.";
};

$("help").open = !done().length;
save();
render(false);
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description="Build the real-rationale evaluation set and its label sheet.")
    p.add_argument("--bt-dir", help="folder with panel.npz and events.parquet; rebuilds the jsonl")
    p.add_argument("--bot-repo", default=str(HERE.parent.parent / "ai-trading-bot"))
    p.add_argument("--merge", metavar="LABELS", help="labels.jsonl exported from the label sheet")
    args = p.parse_args()

    if args.merge:
        rows = read_jsonl(REAL_SET)
        labeled, changed = merge(rows, read_jsonl(args.merge))
        write_jsonl(REAL_SET, rows)
        print(f"{labeled} of {len(rows)} rows now carry a human label"
              + (f"; {changed} replaced an earlier one" if changed else ""))
        return
    if args.bt_dir:
        rows = build(args.bt_dir, args.bot_repo, read_jsonl(REAL_SET) if REAL_SET.exists() else ())
        write_jsonl(REAL_SET, rows)
        print(f"wrote {len(rows)} rows to {REAL_SET}")
    rows = read_jsonl(REAL_SET)
    write_text(SHEET, sheet_html(rows))
    print(f"wrote {sum(1 for r in rows if not r.get('duplicate_of'))} cases to {SHEET}")


if __name__ == "__main__":
    main()
