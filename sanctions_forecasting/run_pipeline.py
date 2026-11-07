#!/usr/bin/env python
"""Run the sanctions pipeline end to end.

    python run_pipeline.py                      # pilot window from config.py (1-31 March 2022)
    python run_pipeline.py --deep               # also read each OFAC action page (counts, programs, sectors)
    python run_pipeline.py --skip-ofac          # EU manual calendar only (works offline once prices are cached)
    python run_pipeline.py --use-saved-events   # reuse data/processed/sanctions_events.csv, no scraping

Outputs go to data/processed/ and outputs/ (CSV files you can open in Excel).
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

import config
from src import event_study as es
from src import events as ev
from src import features_models as fm
from src import prices as px
from src import utils


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=config.START)
    ap.add_argument("--end", default=config.END)
    ap.add_argument("--deep", action="store_true", help="download each OFAC action page")
    ap.add_argument("--skip-ofac", action="store_true", help="do not scrape OFAC")
    ap.add_argument("--scrape-eu", action="store_true", help="also scrape pages listed in config.COUNCIL_PAGES")
    ap.add_argument("--use-saved-events", action="store_true", help="load events from the saved CSV")
    ap.add_argument("--refresh-prices", action="store_true")
    ap.add_argument("--refresh-web", action="store_true", help="ignore cached HTML and download again")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("pipeline")
    utils.ensure_dirs()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    # 1. Prices (with history before `start` for the estimation window and lags)
    log.info("1/5 prices")
    prices = px.load_prices(px.all_tickers(), start - pd.Timedelta(days=config.PRICE_BUFFER_DAYS),
                            end + pd.Timedelta(days=config.FORWARD_BUFFER_DAYS), refresh=args.refresh_prices)
    px.audit_prices(prices).to_csv(config.OUTPUTS / "price_audit.csv", index=False)
    assets = [a for group in config.ASSETS.values() for a in group if a in prices.columns]

    # 2. Sanctions events
    log.info("2/5 sanctions events")
    saved = config.DATA_PROCESSED / "sanctions_events.csv"
    if args.use_saved_events and saved.exists():
        events = pd.read_csv(saved, parse_dates=["date"])
        for col in ev.FLAG_COLUMNS + ["tightening", "easing"]:
            events[col] = events[col].astype(bool)
    else:
        events = ev.build_events(start, end, deep=args.deep, skip_ofac=args.skip_ofac,
                                 scrape_eu=args.scrape_eu, refresh=args.refresh_web)
        events.to_csv(saved, index=False)
    relevant = ev.filter_relevant(events)
    relevant.to_csv(config.DATA_PROCESSED / "sanctions_events_relevant.csv", index=False)
    log.info("   %d events, %d relevant (%s)", len(events), len(relevant),
             relevant["authority"].value_counts().to_dict())

    # 3. Align events to each asset's trading days
    log.info("3/5 align to trading days")
    aligned = ev.align_events(relevant, prices, assets)
    aligned.to_csv(config.DATA_PROCESSED / "events_aligned.csv", index=False)

    # 4. Event study
    log.info("4/5 event study")
    cars = es.attach_event_info(es.run_event_study(aligned, prices), relevant)
    cars.to_csv(config.OUTPUTS / "event_study_cars.csv", index=False)
    if not cars.empty:
        es.summarize_cars(cars).to_csv(config.OUTPUTS / "event_study_summary.csv", index=False)
        es.summarize_cars(es.explode_sectors(cars), by=("asset", "sector", "direction", "window")) \
            .to_csv(config.OUTPUTS / "event_study_by_sector.csv", index=False)

    # 5. Features and 'does it add value?' comparison
    log.info("5/5 features and models")
    sentiment = fm.load_sentiment()
    panel = fm.build_panel(prices, aligned.merge(relevant, on="event_id"), sentiment, start, end)
    panel.to_csv(config.DATA_PROCESSED / "panel.csv")
    results = fm.evaluate(panel)
    results.to_csv(config.OUTPUTS / "ablation_results.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nEvents per direction:\n", relevant["direction"].value_counts().to_string())
    if not cars.empty:
        print("\nAverage CAR by asset and direction (reaction window [0,1]):")
        s = es.summarize_cars(cars)
        print(s[s["window"] == "[0,1]"].to_string(index=False))
    print("\nModel comparison (lower RMSE / higher accuracy than price_only = news adds value):")
    print(results.to_string(index=False) if not results.empty else "not enough data for a split")
    print(f"\nFiles written to {config.OUTPUTS} and {config.DATA_PROCESSED}")


if __name__ == "__main__":
    main()
