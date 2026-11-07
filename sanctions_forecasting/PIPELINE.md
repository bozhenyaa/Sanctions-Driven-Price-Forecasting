# Sanctions pipeline: how to run it

## What it does

| Step | Module | Output |
|---|---|---|
| 1. Prices | `src/prices.py` | `data/raw/prices.csv`, `outputs/price_audit.csv` |
| 2. Sanctions events (OFAC + EU) | `src/sanctions_ofac.py`, `src/sanctions_eu.py`, `src/events.py` | `data/processed/sanctions_events*.csv` |
| 3. Align events to trading days | `src/events.py` | `data/processed/events_aligned.csv` |
| 4. Event study (good or bad, for which asset?) | `src/event_study.py` | `outputs/event_study_*.csv` |
| 5. Does news / sanctions add value? | `src/features_models.py` | `outputs/ablation_results.csv` |

## Folder structure

```
config.py                   all settings (tickers, windows, relevant programs, keywords)
run_pipeline.py             runs steps 1-5
requirements.txt
data/manual/eu_events_manual.csv   curated EU calendar (edit by hand)
data/raw/                   cached prices and downloaded web pages (created at runtime)
data/processed/             clean tables (created at runtime)
outputs/                    results to show the professor
src/                        the modules above
tests/test_smoke.py         offline tests
```

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # offline checks, should print "8 passed"
python run_pipeline.py                   # pilot window: 1-31 March 2022
python run_pipeline.py --deep            # also read each OFAC action page (counts, programs, sectors)
python run_pipeline.py --skip-ofac       # EU manual calendar only
python run_pipeline.py --use-saved-events
```

Before the first scrape, put a real contact e-mail into `USER_AGENT` in `config.py`.

## Plugging in your own work

- **Prices:** if you already have yfinance code, save a CSV of adjusted close prices
  (dates in the first column, one column per ticker) as `data/raw/prices.csv`. It must cover
  about 260 days before the start date and 20 days after the end date.
- **Sentiment model:** write one CSV, `data/processed/sentiment_daily.csv`, with columns
  `date, sentiment` (or `date, ticker, sentiment`). Each score must use only news published
  up to the close of that day. Without this file the sentiment models are skipped.

## What was and was not tested

- Tested offline: parsers on mock pages that copy the structure of the real OFAC and Council
  pages, trading-day alignment, event-study maths (a planted +6% jump is recovered), models,
  all run modes.
- Not tested: live downloads from OFAC, the Council site and Yahoo Finance. The OFAC listing
  and action pages were inspected in November 2026 and the parser follows their link patterns,
  but spot-check the first scrape: compare `data/processed/sanctions_events.csv` with
  https://ofac.treasury.gov/recent-actions for a few dates.

## Decisions to be able to defend

- **Event dates:** OFAC date comes from the action URL (YYYYMMDD). EU dates come from Council
  press releases or the Official Journal, not from the consolidated list or the Sanctions Map,
  which have historically lagged by days or weeks.
- **No timestamps:** OFAC pages show a date but no time. `config.AFTER_CLOSE` moves events to the
  next trading day if you want to treat them as after-close. The [-1,0], [0,1] and [0,5] windows
  show how sensitive results are to that choice.
- **Clustered events:** in March 2022 many events fall within days of each other, so windows
  overlap. Events on the same trading day are counted once in the summaries. Treat results as
  indicative.
- **Small sample:** one month gives roughly 20 trading days per asset. The models print a
  warning when the test set has fewer than 30 rows.
- **EU package numbers differ between sources.** The pipeline uses dates only.
