"""Price data (Yahoo Finance via yfinance): download, cache, returns and a data audit.

If you already have your own yfinance code, you can keep it: the rest of the
pipeline only needs a DataFrame of adjusted close prices with a DatetimeIndex
and one column per ticker.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger(__name__)


def all_tickers() -> list[str]:
    assets = [t for group in config.ASSETS.values() for t in group]
    return list(dict.fromkeys(assets + config.BENCHMARKS))  # unique, order kept


def load_prices(tickers: list[str], start, end, cache_path: Path | None = None,
                refresh: bool = False) -> pd.DataFrame:
    """Adjusted close prices for `tickers` between `start` and `end` (inclusive).

    Uses data/raw/prices.csv when it already covers the request, so results
    do not change between runs (yfinance is an unofficial wrapper and can
    return slightly different data later).
    """
    cache_path = Path(cache_path or config.DATA_RAW / "prices.csv")
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        covers = (set(tickers) <= set(cached.columns)
                  and cached.index.min() <= start + pd.Timedelta(days=5)
                  and cached.index.max() >= end - pd.Timedelta(days=5))
        if covers:
            return cached.loc[start:end, tickers]

    import yfinance as yf  # imported here so offline tests do not need it

    raw = yf.download(tickers, start=start.strftime("%Y-%m-%d"),
                      end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                      auto_adjust=True, progress=False)
    close = raw["Close"] if "Close" in raw else raw
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.sort_index().dropna(how="all")
    close.index = pd.to_datetime(close.index)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)

    missing = [t for t in tickers if t not in close.columns]
    if missing:
        log.warning("No data returned for: %s", missing)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(cache_path)
    return close[[t for t in tickers if t in close.columns]]


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns per ticker (computed on each ticker's own trading days)."""
    return prices.pct_change()


def audit_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: coverage, missing values and suspicious returns.

    This is the 'verify data quality' table for the Data Understanding phase.
    """
    rets = prices.pct_change()
    rows = []
    for t in prices.columns:
        s = prices[t]
        r = rets[t].dropna()
        rows.append({
            "ticker": t,
            "first_date": s.first_valid_index(),
            "last_date": s.last_valid_index(),
            "n_rows": int(s.count()),
            "missing_pct": round(100 * s.isna().mean(), 2),
            "zero_return_days": int((r == 0).sum()),
            "max_abs_return_pct": round(100 * r.abs().max(), 2) if len(r) else None,
            "days_over_10pct": int((r.abs() > 0.10).sum()),
        })
    return pd.DataFrame(rows)
