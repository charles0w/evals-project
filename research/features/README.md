# Signal tables for batch 6

Each script builds one table of signal values from public filings and prices, as they were known at the time. None of them looks at a later return. The rules for using them are in [`../PROTOCOL-batch6.md`](../PROTOCOL-batch6.md).

| Script | What | Data, all from Hugging Face |
|---|---|---|
| `build_insider.py` | insiders' own trades (Form 4) | `ZipLime/insider-trading` (Apache 2.0) |
| `build_eightk.py` | exact earnings times and company events (8-K) | `ZipLime/sec-8k-events`, `ZipLime/earnings-calendar` (Apache 2.0), `alea-institute/kl3m-data-edgar-8-k` (CC BY 4.0, ALEA Institute) |
| `build_calls.py` | tone and wording of earnings calls | `defeatbeta/yahoo-finance-data` (ODC-BY), `zcyeee/sp500-earnings-call-turns` (MIT), word list from PyPI `pysentiment2` |
| `build_accounts.py` | company accounts as first reported | `ZipLime/company-fundamentals`, `ZipLime/earnings-calendar` (Apache 2.0) |
| `build_holders.py` | funds (13F), Congress, analyst surprises | `ZipLime/institutional-portfolio-13f` (Apache 2.0), `ZipLime/congress-trading` (CC0), `sovai/earnings_surprise` (no licence stated, "academic research access", so its values are not republished) |
| `build_prices.py` | price patterns, expected report dates, the Fed calendar | the price panel, `ZipLime/fomc-events` |

They expect one working folder, `SIGNAL_WORK`, with `hfdata/` (the batch 1 tables), `bt/` (the batch 1 panel) and `b6/data/<name>/` (the new downloads). They write to `b6/features/`. They are the builders' working scripts, moved here so that the numbers can be checked. Order: eightk, then prices, then the others, then [`../signals/panel2.py`](../signals/panel2.py).

`download.py` fetches a dataset: `python3 -I download.py <dataset> <folder> [path prefixes]`. `build_accounts.py` expects a copy of it at `b6/dl.py`. No downloaded data is in this repo, only results. The Loughran-McDonald word list is free for research, and its authors ask for a licence for commercial use.

## The next 2,000 stocks (batch 7)

[`small/`](small/) holds what is different for the stocks ranked 1,001 to 3,000. The signal definitions are the same. What changes is the panel, and which company a ticker belonged to in which year.

1. `small/panel7.py` builds the panel. It also cleans the list of stock splits: the source lists 19 of them twice, which breaks the $5 rule for 21 small stocks. Use its `hfclean/` folder as `SIGNAL_DATA_DIR` from here on. In the top 1,000 the fault moves no result of batch 6 by more than 0.07 in t.
2. `small/builders.patch` holds the changes to four of the builders above (`patch -p1` in a copy of this folder). Nearly all of it is company numbers of renamed or merged companies.
3. `small/bt_events.py` and `small/run7.py` build the price signals, `small/events7.py` the earnings events.
