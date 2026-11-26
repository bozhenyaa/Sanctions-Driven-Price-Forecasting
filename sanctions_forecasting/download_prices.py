#!/usr/bin/env python
"""Build the multi-year adjusted-close cache used by ``run_pipeline.py``.

Examples
--------
From the ``sanctions_forecasting`` directory:

    python download_prices.py
    python download_prices.py --start 2020-01-01 --end 2026-10-28

The output is the bronze table ``data/bronze/prices/yahoo_adjusted_close.csv``
and the matching silver price/return tables.  Columns use the stable analytical
identifiers configured in ``config/config.yaml`` (for example ``BRENT`` rather
than Yahoo's ``BZ=F``).
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

import config
from src.prices import all_tickers, audit_prices, write_silver_prices


log = logging.getLogger(__name__)

def normalise_prices(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Return a clean wide price table with a timezone-naive Date index.

    The pipeline reads the first CSV column as its index, so this function also
    makes duplicate dates, duplicate ticker columns, and Yahoo's occasional
    timezone-aware index harmless before the file is written.
    """
    out = prices.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out.loc[out.index.notna()]
    out = out.loc[~out.index.duplicated(keep="last")].sort_index()
    out = out.loc[:, ~out.columns.duplicated(keep="last")]
    out = out.reindex(columns=list(tickers)).apply(pd.to_numeric, errors="coerce")
    out.index.name = "Date"
    return out.dropna(how="all")


def close_from_download(raw: pd.DataFrame | pd.Series, tickers: Sequence[str]) -> pd.DataFrame:
    """Extract the Close level from either yfinance column layout.

    yfinance normally returns columns in ``(Price, Ticker)`` order, but some
    versions or single-ticker calls return a flat table.  Supporting both keeps
    this script compatible with the notebook's simple ``[\"Close\"]`` approach.
    """
    if raw is None or raw.empty:
        return pd.DataFrame()

    requested = list(tickers)
    if isinstance(raw, pd.Series):
        return raw.to_frame(name=requested[0]) if len(requested) == 1 else pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        data: dict[str, pd.Series] = {}
        for ticker in requested:
            matches = [column for column in raw.columns if ticker in column and "Close" in column]
            if matches:
                data[ticker] = raw[matches[0]]
        return pd.DataFrame(data, index=raw.index)

    present = [ticker for ticker in requested if ticker in raw.columns]
    if present:
        return raw[present].copy()
    if len(requested) == 1 and "Close" in raw.columns:
        return raw["Close"].to_frame(name=requested[0])
    return pd.DataFrame(index=raw.index)


def _download_once(
    downloader: Callable[..., pd.DataFrame], tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None
) -> pd.DataFrame:
    """Request adjusted closes once, treating a supplied end date as inclusive."""
    request = {
        "tickers": list(tickers),
        "start": start.strftime("%Y-%m-%d"),
        "auto_adjust": True,
        "progress": False,
        "group_by": "column",
    }
    # Yahoo's end argument is exclusive.  Omitting it deliberately means
    # "latest available close", which is useful for a routinely refreshed cache.
    if end is not None:
        request["end"] = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return close_from_download(downloader(**request), tickers)


def download_adjusted_closes(
    tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None, downloader: Callable[..., pd.DataFrame] | None = None
) -> pd.DataFrame:
    """Download canonical columns in bulk, then retry omitted Yahoo symbols."""
    if not tickers:
        raise ValueError("At least one ticker is required.")

    if downloader is None:
        import yfinance as yf  # kept local so offline tests do not need yfinance

        downloader = yf.download

    canonical = list(tickers)
    yahoo_symbols = [config.yahoo_symbol(ticker) for ticker in canonical]
    prices = _download_once(downloader, yahoo_symbols, start, end)
    prices = prices.rename(columns={config.yahoo_symbol(ticker): ticker for ticker in canonical})
    missing = [ticker for ticker in canonical if ticker not in prices or prices[ticker].dropna().empty]

    # A bulk Yahoo request can occasionally omit an otherwise valid symbol.
    # Retrying just those symbols avoids discarding the successfully downloaded
    # portion of a large dataset.
    for ticker in missing:
        yahoo_symbol = config.yahoo_symbol(ticker)
        retried = _download_once(downloader, [yahoo_symbol], start, end)
        if yahoo_symbol in retried and not retried[yahoo_symbol].dropna().empty:
            prices[ticker] = retried[yahoo_symbol]

    return normalise_prices(prices, canonical)


def merge_prices(existing: pd.DataFrame, downloaded: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Keep existing history and prefer fresh non-null values for matching dates."""
    old = normalise_prices(existing, tickers) if not existing.empty else pd.DataFrame(columns=tickers)
    fresh = normalise_prices(downloaded, tickers)
    return normalise_prices(fresh.combine_first(old), tickers)


def read_prices(path: Path, tickers: Sequence[str]) -> pd.DataFrame:
    """Read an existing pipeline cache without assuming its date header name."""
    if not path.exists():
        return pd.DataFrame(columns=tickers)
    return normalise_prices(pd.read_csv(path, index_col=0, parse_dates=True), tickers)


def write_prices(prices: pd.DataFrame, path: Path) -> None:
    """Atomically replace the cache only after a complete CSV has been created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    prices.to_csv(temporary, index_label="Date")
    os.replace(temporary, path)


def parse_date(value: str, option: str) -> pd.Timestamp:
    """Give a concise CLI error for invalid date arguments."""
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{option} must be a date such as 2022-01-01") from error
    if pd.isna(parsed):
        raise argparse.ArgumentTypeError(f"{option} must be a date such as 2022-01-01")
    if parsed.tz is not None:
        parsed = parsed.tz_localize(None)
    return parsed.normalize()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=parse_date(config.PRICE_START, "--start"),
                        type=lambda value: parse_date(value, "--start"),
                        help=f"first requested date, including history buffer (default: {config.PRICE_START})")
    parser.add_argument("--end", default=parse_date(config.PRICE_END, "--end"),
                        type=lambda value: parse_date(value, "--end"),
                        help=f"last requested date, including target buffer (default: {config.PRICE_END})")
    parser.add_argument("--output", type=Path, default=config.BRONZE_PRICES,
                        help="pipeline price-cache CSV to write")
    parser.add_argument("--audit-output", type=Path, default=config.GOLD_QUALITY / "price_audit.csv",
                        help="data-quality audit CSV to write")
    parser.add_argument("--tickers", nargs="+", default=all_tickers(), metavar="TICKER",
                        help="canonical instrument ids to download (default: retained assets and benchmarks)")
    parser.add_argument("--no-merge", action="store_true",
                        help="replace rather than retain dates already present in the output CSV")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.end is not None and args.end < args.start:
        raise SystemExit("--end must be on or after --start")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tickers = list(dict.fromkeys(args.tickers))
    downloaded = download_adjusted_closes(tickers, args.start, args.end)
    if downloaded.empty:
        raise RuntimeError("Yahoo Finance returned no usable close prices; the existing cache was not changed.")

    missing_from_download = [ticker for ticker in tickers if downloaded[ticker].dropna().empty]
    if missing_from_download:
        log.warning("No usable Yahoo Finance data returned for: %s", ", ".join(missing_from_download))

    prices = downloaded if args.no_merge else merge_prices(read_prices(args.output, tickers), downloaded, tickers)
    write_prices(prices, args.output)
    write_silver_prices(prices)

    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    audit = audit_prices(prices)
    audit.to_csv(args.audit_output, index=False)
    first, last = prices.index.min().date(), prices.index.max().date()
    log.info("Wrote %d dates x %d tickers to %s (%s to %s)", len(prices), len(prices.columns),
             args.output, first, last)
    log.info("Wrote price audit to %s", args.audit_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
