# Sanctions, news, and price pipeline

The pipeline tests whether GDELT news and OFAC/EU sanctions improve short-horizon forecasts for the retained defence and commodity instruments. It uses a bronze/silver/gold layout so source material, cleaning rules, and model-ready data are not mixed together.

![Architecture](../reports/figures/checks/architecture.png)

## Configure the analysis first

Edit [`config/config.yaml`](../config/config.yaml) before downloading anything.

- `analysis.start` and `analysis.end` are the dates to analyse.
- `price_history_days` and `price_forward_days` add the history required for event-study estimation, lagged features, and forward targets.
- `instruments` is the full current price universe. Its keys are the stable names used in datasets; `yahoo` is the Yahoo Finance symbol.
- `benchmarks` and the per-instrument `benchmark` select the event-study market benchmark.
- `news` holds the exact GDELT source, theme, timing, and quality filters.

The current universe intentionally replaces the old broad basket:

| Group | Dataset column | Yahoo Finance symbol |
|---|---|---|
| Defence | `LMT`, `RTX`, `NOC`, `ITA` | same as column |
| Defence | `RHM` | `RHM.DE` |
| Commodity | `BRENT` | `BZ=F` |
| Commodity | `TTF_GAS` | `TTF=F` |
| Commodity | `WHEAT` | `ZW=F` |

The price downloader writes only this configured universe and its required benchmarks. Symbols from the previous basket are no longer consumed by the pipeline.

## Data layers

All pipeline data live at the repository root in `data/`.

| Layer | Purpose | Main outputs |
|---|---|---|
| Bronze | Source-shaped, reproducible inputs; no modelling transformations | `bronze/prices/yahoo_adjusted_close.csv`, `bronze/news/gdelt/*.csv`, `bronze/web/` |
| Silver | Validated and standardised tables | `silver/prices/prices_clean.csv`, `silver/prices/returns.csv`, `silver/news/gdelt_articles.csv`, `silver/sanctions/` |
| Gold | Analysis-ready features, quality checks, and results | `gold/news/news_daily.csv`, `gold/features/`, `gold/event_study/`, `gold/models/`, `gold/quality/` |

`data/manual/eu_events_manual.csv` is a curated source input, rather than a derived layer. It remains editable by hand and is combined with the scraped Council material in the silver sanctions table.

## What has been completed

- The analysis period, retained eight-instrument universe, Yahoo symbols, benchmarks, and GDELT filters are now configured in one place: `config/config.yaml`.
- The former broad stock basket was removed from the active pipeline. Price downloads retain only the configured instruments and benchmarks.
- Data are organised as bronze (source inputs), silver (cleaned tables), and gold (news features, model panels, audits, and results).
- The GDELT transformations from the DM&ML notebook are now reproducible Python code: source/theme filtering, URL de-duplication, tone parsing, New York-time conversion, and a no-look-ahead market-close rule.

## Next steps

1. **Validate the modelling inputs.** Check `data/gold/quality/price_audit.csv` and `data/gold/news/news_daily.csv` for missing prices, unusual price jumps, news-volume changes, and correct date coverage. Confirm that the original GDELT export is in `data/bronze/news/gdelt/`.

2. **Build and inspect the combined feature panel.** Run the pipeline with `--refresh-news`, then inspect `data/gold/features/market_news_sanctions_panel.csv`. It combines return lags with GDELT tone, news volume/theme features, and aligned OFAC/EU sanctions variables: `ev_n`, `ev_tight`, `ev_ease`, and `ev_designated`. Check that after-close and weekend news are assigned to the next trading session.

3. **Test whether sanctions and news sentiment add predictive value.** Compare the chronological, embargoed ablations in `data/gold/models/ablation_results.csv`: `price_only`, `price+sanctions`, `price+sentiment`, `price+gdelt_news`, and their sanctions combinations. Evaluate both next-day (`fwd1`) and next-week (`fwd5`) forecasts using RMSE, direction accuracy, accuracy, and AUC where available.

4. **Interpret and stress-test the findings.** Compare the model results with the CAR results in `data/gold/event_study/`. Then rerun sensitivity checks with alternative analysis windows, lag lengths, and `AFTER_CLOSE` settings. Record whether the sanctions-plus-news model improves consistently rather than only for one period or asset group.

## Run it

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Obtain the entire buffered price range implied by config/config.yaml.
python sanctions_forecasting/download_prices.py

# Build silver/gold data and models using the configured analysis dates.
python sanctions_forecasting/run_pipeline.py

# Offline checks.
python -m pytest sanctions_forecasting/tests -q
```

`download_prices.py --start YYYY-MM-DD --end YYYY-MM-DD` overrides the requested price dates for a one-off refresh. Its `--tickers` option accepts the configured dataset-column names (for example `BRENT`, not `BZ=F`). A supplied end date is inclusive.

Useful pipeline modes:

```bash
python sanctions_forecasting/run_pipeline.py --deep
python sanctions_forecasting/run_pipeline.py --skip-ofac
python sanctions_forecasting/run_pipeline.py --use-saved-events
python sanctions_forecasting/run_pipeline.py --refresh-prices
python sanctions_forecasting/run_pipeline.py --refresh-news
python sanctions_forecasting/run_pipeline.py --refresh-web
```

Before the first OFAC/Council scrape, replace the placeholder contact address in `sanctions_forecasting/config.py`'s `USER_AGENT`.

## GDELT news input

[`src/DM&ML_Prueba1_un_mes.ipynb`](src/DM&ML_Prueba1_un_mes.ipynb) defines the source contract. Use its BigQuery query against `gdelt-bq.gdeltv2.gkg_partitioned`, then place the **unmodified CSV export(s)** in:

```
data/bronze/news/gdelt/
```

Run `python sanctions_forecasting/run_pipeline.py --refresh-news` after adding
or replacing an export so the silver and gold news tables are rebuilt.

Each export must contain the GDELT fields used by the notebook: `GKGRECORDID`, `DATE`, `SourceCommonName`, `DocumentIdentifier`, `V2Themes`, `V2Tone`, and `TranslationInfo`. The pipeline then performs the notebook's transformations in code:

1. Parse `V2Tone` into numeric tone components.
2. Parse the GDELT `DATE` timestamp as UTC and convert it to New York time.
3. De-duplicate articles by `DocumentIdentifier`, retain articles with at least 100 words, and apply the configured source whitelist and theme flags.
4. Treat news after the configured New York market close as available on the next session; weekend/holiday material is rolled to the next asset trading day when building the feature panel.
5. Write cleaned articles to silver and daily GDELT counts, theme coverage, and tone/sentiment features to gold.

This replaces the old requirement to manually create `sentiment_daily.csv`. The daily `sentiment` compatibility column is derived from GDELT tone, so the forecasting models receive explicit GDELT features as well as the historical sentiment-compatible feature.

## Pipeline flow

| Step | Input layer | Module | Output layer |
|---|---|---|---|
| 1. Download and validate prices | Configuration → bronze | `download_prices.py`, `src/prices.py` | bronze prices, silver clean prices/returns, gold price audit |
| 2. Clean and aggregate GDELT news | bronze news | `src/news.py`, `src/features_models.py` | silver articles, gold daily news features |
| 3. Collect sanctions | manual + bronze web cache | `src/sanctions_ofac.py`, `src/sanctions_eu.py`, `src/events.py` | bronze web cache, silver sanctions tables |
| 4. Align events and run event study | silver prices/sanctions | `src/events.py`, `src/event_study.py` | gold event-study tables |
| 5. Build forecasting panel and evaluate | silver/gold inputs | `src/features_models.py` | gold feature panel and model comparison |

## Add a pipeline image

Save the image in `reports/figures/`, for example
`reports/figures/pipeline_overview.png`. Add this Markdown where you want the
image to appear:

```markdown
![Bronze, silver, and gold pipeline](../reports/figures/pipeline_overview.png)
```

The `../` is needed because this guide is inside `sanctions_forecasting/`.
Use a relative path so the image renders locally and on GitHub. If you need a
fixed display width, Markdown also permits HTML:

```html
<img src="../reports/figures/pipeline_overview.png" alt="Bronze, silver, and gold pipeline" width="900">
```

## Reproducibility notes

- Bronze files should be retained between runs. Refreshing an upstream source is explicit (`--refresh-prices` or `--refresh-web`).
- Price and GDELT raw files can be large and are ignored by Git. Keep a record of the BigQuery query period and export date with the project submission.
- GDELT's `DATE` is a processing timestamp, not necessarily the original publication time. The close-time rule is therefore conservative, but still cannot prove intraday publication availability.
- OFAC pages show dates but not reliable timestamps. Set `AFTER_CLOSE` in `config.py` if a sensitivity analysis should move an authority's events to the following trading day.
