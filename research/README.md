# Signal research, December 2026

We looked for trading signals that could improve [ai-trading-bot](https://github.com/charles0w/ai-trading-bot), wrote down how we would judge them, and then tested 27. **None passed.** One reached "weak".

That is a useful answer. The bot trades a known idea (stocks keep drifting after an earnings surprise) on large US companies. In 63,000 earnings events since 2008 we could not find that drift in a form large enough to trade, and the options the bot would buy cost far more than the drift is worth.

## The four findings that matter

**1. The bot arrives after the move.** Rank companies by earnings surprise and compare the best with the worst, 2008-2022, market moves removed:

| Window | Best minus worst | t |
|---|---|---|
| 20 days ending before the print | +1.0% | 5.1 |
| the announcement itself | +2.3% | 15.3 |
| **20 days starting two sessions after, where the bot trades** | **+0.3%** | **0.8** |
| 20 days starting 25 to 55 sessions after | +0.1% | 0.4 |
| random dates, same stocks and scores | +0.4% | 2.9 |

Surprises matter a great deal, just not once they are public. The first row cannot be traded, because it needs the surprise before it is announced.

The last row is the telling one. Attach the same scores to random days and the "effect" is just as large as after a print. So the +0.3% is not about earnings. It reflects that surviving companies with frequent good surprises are the sample's long-run winners. Any future signal has to beat this placebo, not zero.

**2. The shipped model learned its training period, not a signal.** It scores +0.78% (t = 3.9) in 2023-2026, which overlaps its training data, and -0.30% (t = -1.6) in 2008-2022, which it never saw.

**3. On live calls the model equals "always say up".** 53.2% against 53.2% on the same 111 rows.

**4. The options are expensive.** After a print, 94% of the at-the-money options the bot looked at were priced above that stock's own usual post-print volatility. With a 12% median quoted spread, the median trade needs the stock to move about 1.7% in five days to break even.

## Results

Positive numbers mean the top-ranked group beat the bottom-ranked group, after removing market moves. PASS needed t of 2.8 to 2.9 in the first period and the same sign in the second. WEAK needed 2.0.

| | Signal | Expected | 2008-2022 | t | 2023-2026 | t | Verdict |
|---|---|---|---|---|---|---|---|
| E01 | Earnings surprise (the bot's core idea) | + | +0.29% | +0.82 | +0.14% | +0.30 | FAIL |
| E02 | Surprise and price reaction agree | + | -0.15% | -0.75 | -0.24% | -0.80 | FAIL |
| E04 | Big misses keep falling | - | +0.02% | +0.37 | +0.04% | +0.82 | FAIL |
| E07 | Surprise ranked within its sector | + | +0.16% | +0.87 | -0.38% | -0.98 | FAIL |
| E03 | Lottery-like stocks fade after the print | - | -0.40% | -2.12 | -0.06% | -0.20 | WEAK |
| E08 | Unexplained announcement volume | + | +0.30% | +1.45 | +0.56% | +1.48 | FAIL |
| N01 | Gap holds + heavy volume + momentum | + | +0.03% | +0.63 | +0.04% | +1.08 | FAIL |
| N02 | Good news, but not in lottery stocks | + | +0.04% | +0.48 | -0.11% | -0.92 | FAIL |
| E05 | Twelve quarters of surprise history | + | -2.12 IC x100 | -1.79 | -1.03 IC x100 | -0.54 | FAIL |
| E06 | Later-reporting peers confirm | + | +0.07% | +0.35 | -0.13% | -0.55 | FAIL |
| N03 | Surprise x how persistent the firm's surprises are | + | -0.09% | -0.66 | +0.21% | +1.74 | FAIL |
| N04 | Reaction matches the last three | + | -0.28% | -0.98 | -0.12% | -0.44 | FAIL |
| D01 | 12 months of announcement reactions | + | +0.16% | +0.79 | +0.48% | +2.06 | FAIL |
| D02 | One-month return x turnover | + | -0.05% | -1.01 | -0.14% | -1.98 | FAIL |
| D03 | Residual momentum | + | +0.63 IC x100 | +0.92 | +1.71 IC x100 | +0.97 | FAIL |
| D04 | Four-part short-term composite | + | -0.09% | -0.18 | +0.06% | +0.09 | FAIL |
| M01 | Volatility-scaled exposure | + | +0.14 Sharpe | +1.16 | -0.24 Sharpe | -2.12 | FAIL |
| S1 | Surprise pays after day 5 | + | +0.25% | +0.95 | +0.22% | +0.56 | FAIL |
| S2 | Past winners fade after the print | - | -0.58% | -2.62 | +0.29% | +1.07 | FAIL |
| S3 | Good news near the 52-week high | + | -0.09% | -0.13 | -0.49% | -0.61 | FAIL |
| S4 | Last quarter's reaction reverses | - | +0.14% | +0.91 | +0.11% | +0.80 | FAIL |
| S5 | Stronger drift on crowded days | + | +0.13% | +0.17 | +1.31% | +1.77 | FAIL |
| S6 | Drift arrives overnight | + | +0.03% | +0.35 | +0.29% | +1.86 | FAIL |
| C1 | Average of ten signals, equal weight | + | +0.65% | +1.63 | +1.03% | +1.33 | FAIL |
| C2 | Ridge model, walk-forward | + | +0.36% | +0.69 | +1.21% | +1.25 | FAIL |
| C3 | Boosted trees, walk-forward | + | +0.20% | +0.36 | +0.89% | +1.23 | FAIL |
| O01 | Rich options after the print do worse (pilot, 52 events) | - | n/a | | rank corr. -0.28 | | FAIL |

D02 and D04 use a later first period (2019 on and 2022 on), because their source papers' data ends there. IC is a rank correlation; M01 is a change in Sharpe ratio.

**Is "none passed" just a weak test?** For the 20-day tests we could have detected roughly 0.35% to 1% depending on the signal. So this rules out large effects, not tiny ones. An edge too small for this test is also too small to pay option costs.

## Patterns across the research

These recur in independent sources and in our own data. Sources and how carefully each was checked are in [`EVIDENCE.md`](EVIDENCE.md).

- **Most of the earnings move is over before a next-day trader can enter.** One study of S&P 500 names measured 1.1 points overnight and 0.26 over the next five days. Two others found about zero for those five days.
- **The option costs more than the drift is worth.** This held in papers, in community post-mortems and in the bot's own snapshots.
- **LLMs describe better than they predict.** Look-ahead-free studies find little stock-picking skill after a model's training cutoff. Our own analyst fits: 0 of 212 numbers in its rationales contradicted the data, and its calls still lost to a coin flip.
- **Averaging weak signals beats picking one, but it did not rescue these.** The equal-weight composite had the best numbers of batch 3 and still failed.
- **Hit rate without a baseline misleads.** So does a backtest without a count of how many were tried.

## What to do with the bot

In order:

1. **Do not fund it.** On this evidence it fails the go-live gate in its own plan.
2. **Merge the outage fix** ([PR #1](https://github.com/charles0w/ai-trading-bot/pull/1)) so it collects data again.
3. **Grade against the market, not against zero.** Score each call on the stock's return minus SPY's, beside an "always up" line.
4. **Score in shares first.** Buy an option only when the predicted move beats that contract's break-even.
5. **Change the LLM's job.** Stop asking it for a direction. Have it answer 15 to 25 fixed yes/no questions about the earnings release (was guidance raised? was the beat a one-off?), and let a small model learn which answers matter. This is an experiment, not a proven fix.
6. **Stop logging calls the analyst itself rejects.** 36 of its 40 calls were below its own 0.5 trade threshold, and 28 of 40 fell outside the 1-to-5-day window. See [error-analysis](../knowledge-base/error-analysis.md).

### Worth logging on paper, not trading

These are leads. Only calls logged from 2027 on can confirm them, because we have now looked at everything earlier.

| Lead | Why it is still interesting | Why it is not a signal yet |
|---|---|---|
| Lottery-like stocks fade in the 5 days after a print (E03) | -0.40%, t = -2.1, and a published mechanism | Nearly zero since 2023 |
| Ten-signal average (C1) | Right sign in both periods | t = 1.6. An early version showed 2.2, and that was a bug |
| Rich options do worse (O01) | Rank correlation -0.28 on the bot's own data | 52 events; the interval just includes zero |
| Past winners fade (S2) | t = -2.6 before 2023 | The sign flipped after 2023 |

The realistic use for E03 is a veto: skip buying stocks that were bid up like lottery tickets before the print.

## How far to trust this

- **Survivorship bias.** The data leaves out companies that were delisted. That usually flatters results, so it does not explain failures, but any future pass needs a better source.
- **Dates before 2023 are inferred** from SEC filings and are off by more than a day about 9% of the time. That adds noise and hides small effects.
- **The surprise measure is year-over-year**, not against analyst forecasts, because historical forecasts are not free.
- **Every test except the O01 pilot was rebuilt blind** by a second agent that could not see the first. That caught three real mistakes in our code: a price filter that peeked at future splits, a gap in surprise history, and a sign error that briefly made the composite look like a lead. The first two changed one verdict (E03 went from FAIL to WEAK) and the third turned C1 from WEAK to FAIL.
- **Two things from the ledger audit look good and should not be trusted.** Reconstructing the calls lost in the September-December outage gives +1.5% versus SPY. It is one season, 69 events and 95% "up" calls.
- **Reddit, X and YouTube are thinly covered.** Reddit and X refuse automated reading, and no video was watched.

## Reproduce it

```bash
pip install "evals-project[research] @ git+https://github.com/charles0w/evals-project"
# Download the parquet files from huggingface.co/datasets/defeatbeta/yahoo-finance-data into $SIGNAL_DATA_DIR
export SIGNAL_DATA_DIR=... SIGNAL_OUT_DIR=...
cd research/signals
python panel.py          # build the point-in-time panel (needs about 6 GB of memory)
python checks.py         # shuffled labels and a planted signal
python test_pead.py      # then test_attention, test_history, test_cross_section, test_community
python test_combined.py <ai-trading-bot> ; python test_options.py <ai-trading-bot>
cd .. && python ledger_audit.py <ai-trading-bot> ; python model_audit.py <ai-trading-bot>
```

| File | What |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md), [`batch 2`](PROTOCOL-batch2.md), [`batch 3`](PROTOCOL-batch3.md) | rules, each committed before its results |
| [`test_queue.json`](test_queue.json) | exact definition and expected sign of the first 18 |
| [`EVIDENCE.md`](EVIDENCE.md) | every research claim with its source and the skeptic's verdict |
| [`results/`](results/) | full output, including other horizons and the bot's 72 names |

None of this is investment advice.
