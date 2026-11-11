# Decision log

> This is a reconstruction of the decisions expressed by the repository as of
> 11 November 2026. It records current defaults and their rationale; it is not
> a contemporaneous historical record. Update the relevant entry when changing
> a material assumption, data source, model design, or evaluation rule.

## Current decisions

### DL-001 - Research scope and workflow

**Decision.** Use the CRISP-DM workflow to test whether daily sanctions events
and news sentiment add predictive value for next-day and next-week defence-stock
returns and commodity prices.

**Implementation.** The end-to-end pipeline creates event-study outputs and an
ablation comparison of price-only, sanctions, and (when available) sentiment
features. See [README.md](README.md) and
[run_pipeline.py](sanctions_forecasting/run_pipeline.py).

### DL-002 - Begin with a March 2022 pilot

**Decision.** Use 1-31 March 2022 as the initial analysis window, with 260
calendar days of price history before it and 20 calendar days after it.

**Rationale.** The extra history supports the event-study estimation window and
return lags; the forward buffer supports one- and five-day targets. Results from
this small pilot are explicitly indicative rather than conclusive. See
[config.py](sanctions_forecasting/config.py) and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-003 - Keep judgement calls in one configuration file

**Decision.** Centralise adjustable research assumptions - dates, tickers,
benchmarks, event windows, relevant programmes, keywords, and modelling
parameters - in `config.py` rather than scattering them through implementation
code.

**Rationale.** This makes assumptions reviewable and easy to revise without
changing pipeline logic. See [config.py](sanctions_forecasting/config.py).

### DL-004 - Use a fixed asset universe with market-appropriate benchmarks

**Decision.** Analyse seven defence instruments (`LMT`, `RTX`, `NOC`, `GD`,
`ITA`, `RHM.DE`, `BA.L`) and five commodity futures (`BZ=F`, `CL=F`, `NG=F`,
`TTF=F`, `ZW=F`). Use `SPY` by default for equity market models, `^STOXX50E`
for `RHM.DE`, and `^FTSE` for `BA.L`; use a constant-mean model for commodity
futures.

**Rationale.** Commodity futures do not have an obvious equity-market benchmark,
while European and UK equities should be compared with their local markets. See
[config.py](sanctions_forecasting/config.py) and
[event_study.py](sanctions_forecasting/src/event_study.py).

### DL-005 - Use cached adjusted-close prices and audit their quality

**Decision.** Obtain adjusted-close prices through `yfinance`, reuse a local
cache by default, and write a coverage/missingness/outlier audit for every run.

**Rationale.** Cached inputs make reruns stable even if the upstream provider
changes historical data. A refresh is explicit, and the audit exposes suspect
series before modelling. See [prices.py](sanctions_forecasting/src/prices.py).

### DL-006 - Build a standardised, relevance-filtered sanctions calendar

**Decision.** Combine OFAC and EU material into one event table; retain events
relevant to the Russia or Belarus programmes and selected action categories;
exclude enforcement, neutral, and manually excluded events. Classify remaining
events as tightening, easing, or mixed and assign sector tags from configurable
keywords.

**Rationale.** The analysis is designed to focus on announcements plausibly
capable of moving the selected defence and commodity assets. See
[events.py](sanctions_forecasting/src/events.py) and
[config.py](sanctions_forecasting/config.py).

### DL-007 - Prefer legally meaningful announcement dates

**Decision.** Derive OFAC dates from the date encoded in action URLs. Date EU
events from Council press releases or Official Journal material, supported by a
curated manual calendar; optionally supplement it with configured Council pages.
Do not date EU events from the consolidated list or EU Sanctions Map.

**Rationale.** The latter sources can lag the underlying announcement or legal
act. The manual calendar also preserves source URLs and review notes. See
[sanctions_ofac.py](sanctions_forecasting/src/sanctions_ofac.py),
[sanctions_eu.py](sanctions_forecasting/src/sanctions_eu.py), and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-008 - Prevent timing leakage using asset-specific trading calendars

**Decision.** Map an event to the first trading day on or after its date for
each asset separately. Treat OFAC and EU events as available on their stated
date by default; retain an `AFTER_CLOSE` switch for sensitivity analysis.

**Rationale.** Assets trade on different exchanges and calendars. Rolling
weekend and holiday events forward, rather than backward, avoids using
information before it would have been observable. See
[events.py](sanctions_forecasting/src/events.py) and
[config.py](sanctions_forecasting/config.py).

### DL-009 - Use an event-study design that separates anticipation and reaction

**Decision.** Estimate normal returns from trading days -120 through -20 before
each event, require at least 60 observations, and report cumulative abnormal
returns over `[-1,0]`, `[0,1]`, and `[0,5]` windows. Count same-day events only
once in summary statistics.

**Rationale.** The windows expose anticipation, immediate reaction, and roughly
one trading week, while de-duplication avoids overstating evidence from
clustered events. See [config.py](sanctions_forecasting/config.py) and
[event_study.py](sanctions_forecasting/src/event_study.py).

### DL-010 - Evaluate predictive value chronologically

**Decision.** Build features from five return lags plus sanctions variables and,
when supplied, daily sentiment. Forecast one- and five-day returns with a
time-ordered 70/30 train/test split and an embargo equal to the forecast horizon.
Compare each feature set with a price-only baseline.

**Rationale.** Features at day *t* must use only information available by that
day's close; a chronological split and embargo limit look-ahead leakage from
overlapping targets. The sentiment model is intentionally optional until a
valid `sentiment_daily.csv` is provided. See
[features_models.py](sanctions_forecasting/src/features_models.py) and
[config.py](sanctions_forecasting/config.py).

### DL-011 - Prioritise reproducibility and offline verification

**Decision.** Cache downloaded web material, use an identifiable user agent and
a one-second request delay, and verify core parsing, alignment, event-study, and
modelling logic using offline synthetic smoke tests.

**Rationale.** The pipeline remains testable without network access and avoids
unnecessarily repeated requests. Live source parsers still require a first-run
spot check. See [utils.py](sanctions_forecasting/src/utils.py),
[test_smoke.py](sanctions_forecasting/tests/test_smoke.py), and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

## Constraints and decisions still to make

- **Interpret the pilot cautiously.** March 2022 contains clustered events,
  source timestamps are unavailable, and test samples below 30 rows are marked
  as indicative by the pipeline.
- **Choose and document the sentiment input.** The forecasting code supports a
  close-of-day `sentiment_daily.csv`, but no such processed input is currently
  present, so sentiment-based models are skipped.
- **Confirm the canonical cache location.** Pipeline paths resolve under
  `sanctions_forecasting/data`, while cached raw and processed CSVs also exist
  at the repository root. Decide which location is authoritative before relying
  on a fully offline end-to-end run.
