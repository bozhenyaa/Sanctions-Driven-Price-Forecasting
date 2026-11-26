# Sanctions-Driven-Price-Forecasting

A Python-based project exploring the impact of financial news sentiment and economic sanctions on short-term forecasts of commodity prices and defence-stock returns.

**Research question:** Do daily news sentiment and sanctions announcements (OFAC, EU) improve next-day and next-week forecasts of defence-stock returns and commodity prices. If so, how much?

**Team:** Aranza Itzel Morales Zurita · Claudia Citlali Barco Núñez · Bozhena Pushkar.
**Method:** CRISP-DM, Python

## Data sources and references

| Source | Type | Use in project | Link | Status |
|---|---|---|---|---|
| GDELT | News data | Global news events and tone | [Project site](https://docs.gdeltcloud.com/features/event-coding) | Reviewed |
| OFAC Recent Actions | Sanctions data | US sanction announcement dates | [Treasury](https://ofac.treasury.gov/recent-actions) | Reviewed |
| EU Sanctions Map | Sanctions data | EU sanction announcements | [sanctionsmap.eu](https://www.sanctionsmap.eu/) | Reviewed |
| yfinance | Price data | Defence stocks, ETFs, commodity futures | [GitHub](https://github.com/ranaroussi/yfinance) | Reviewed |
| Loughran-McDonald | Lexicon | Baseline sentiment dictionary | [Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) | Reviewed |
| FNSPID | Dataset and code | Reference news and price dataset, scraper | [Overview](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) · [Paper](https://arxiv.org/abs/2402.06698) | Reviewed |
| Global Sanctions Data Base | Dataset | Historical context on sanctions | [GSDB](https://globalsanctionsdatabase.com/) | Reviewed |

## Pipeline

The runnable pipeline and its data contract are documented in
[`sanctions_forecasting/PIPELINE.md`](sanctions_forecasting/PIPELINE.md). The
analysis dates, retained eight-instrument universe, Yahoo symbols, and GDELT
filters are configured in [`config/config.yaml`](config/config.yaml).

Data use a bronze/silver/gold layout under `data/`: source-shaped Yahoo,
GDELT, and web inputs in bronze; cleaned prices, articles, and sanctions tables
in silver; and daily news features, model panels, quality checks, event studies,
and model outputs in gold.

## Sprint status
- [x] Literature and dataset review
- [ ] Download and tokenise GDELT news
- [ ] Build sanctions event calendar (OFAC, EU)
- [ ] Download prices and compute returns
- [ ] Price-only baseline model

## License
MIT
