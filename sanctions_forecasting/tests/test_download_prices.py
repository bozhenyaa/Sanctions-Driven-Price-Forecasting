"""Offline checks for the pipeline-compatible Yahoo Finance downloader."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download_prices import close_from_download, merge_prices, normalise_prices  # noqa: E402


def test_close_from_multiindex_yfinance_response():
    index = pd.to_datetime(["2022-03-01", "2022-03-02"])
    columns = pd.MultiIndex.from_tuples([
        ("Close", "LMT"), ("Close", "RTX"), ("Open", "LMT"), ("Open", "RTX"),
    ])
    raw = pd.DataFrame([[10, 20, 9, 19], [11, 21, 10, 20]], index=index, columns=columns)

    close = close_from_download(raw, ["LMT", "RTX"])

    assert list(close.columns) == ["LMT", "RTX"]
    assert close.loc[pd.Timestamp("2022-03-02"), "RTX"] == 21


def test_merge_prices_preserves_history_and_fresh_values():
    tickers = ["LMT", "RTX"]
    old = pd.DataFrame({"LMT": [100, 101], "RTX": [200, 201]},
                       index=pd.to_datetime(["2022-03-01", "2022-03-02"]))
    fresh = pd.DataFrame({"LMT": [102, 103], "RTX": [None, 202]},
                         index=pd.to_datetime(["2022-03-02", "2022-03-03"]))

    merged = merge_prices(old, fresh, tickers)

    assert list(merged.columns) == tickers
    assert merged.index.name == "Date"
    assert merged.loc[pd.Timestamp("2022-03-01"), "LMT"] == 100
    assert merged.loc[pd.Timestamp("2022-03-02"), "LMT"] == 102
    assert merged.loc[pd.Timestamp("2022-03-02"), "RTX"] == 201
    assert merged.loc[pd.Timestamp("2022-03-03"), "RTX"] == 202


def test_normalise_prices_deduplicates_and_removes_timezone():
    index = pd.DatetimeIndex(["2022-03-02 00:00:00+00:00", "2022-03-01 00:00:00+00:00",
                              "2022-03-02 00:00:00+00:00"])
    raw = pd.DataFrame({"LMT": [101, 100, 102]}, index=index)

    prices = normalise_prices(raw, ["LMT", "RTX"])

    assert prices.index.tz is None
    assert list(prices.index.strftime("%Y-%m-%d")) == ["2022-03-01", "2022-03-02"]
    assert prices.loc[pd.Timestamp("2022-03-02"), "LMT"] == 102
    assert prices["RTX"].isna().all()
