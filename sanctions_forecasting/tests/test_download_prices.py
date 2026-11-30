"""Offline checks for the pipeline-compatible Yahoo Finance downloader."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download_prices import close_from_download, download_adjusted_closes, merge_prices, normalise_prices  # noqa: E402
from src import prices as pipeline_prices  # noqa: E402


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


def test_download_uses_yahoo_symbol_but_emits_canonical_column():
    calls = []

    def downloader(**kwargs):
        calls.append(kwargs)
        index = pd.to_datetime(["2022-03-01", "2022-03-02"])
        columns = pd.MultiIndex.from_tuples([("Close", "BZ=F")])
        return pd.DataFrame([[100.0], [101.0]], index=index, columns=columns)

    prices = download_adjusted_closes(["BRENT"], pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02"), downloader)

    assert calls[0]["tickers"] == ["BZ=F"]
    assert list(prices.columns) == ["BRENT"]
    assert prices.loc[pd.Timestamp("2022-03-02"), "BRENT"] == 101.0


def test_cache_write_prunes_retired_instruments_without_a_download(tmp_path):
    index = pd.bdate_range("2022-03-01", periods=8)
    cache = tmp_path / "prices.csv"
    pipeline_prices.write_prices(pd.DataFrame({"LMT": range(8), "RETIRED": range(10, 18)}, index=index), cache)

    prices = pipeline_prices.load_prices(["LMT"], index.min(), index.max(), cache_path=cache)
    stored = pd.read_csv(cache)

    assert list(prices.columns) == ["LMT"]
    assert list(stored.columns) == ["Date", "LMT"]


def test_price_coverage_flags_an_effectively_empty_configured_asset():
    index = pd.bdate_range("2022-03-01", periods=10)
    prices = pd.DataFrame({"LMT": range(100, 110), "MISSING_ASSET": [None] * 9 + [50.0]}, index=index)

    coverage = pipeline_prices.price_coverage(
        prices, ["LMT", "MISSING_ASSET"], index.min(), index.max(), min_coverage=0.9, min_observations=5
    )

    assert coverage.set_index("asset").loc["LMT", "usable"]
    assert not coverage.set_index("asset").loc["MISSING_ASSET", "usable"]
    with pytest.raises(ValueError, match="MISSING_ASSET"):
        pipeline_prices.validate_price_coverage(
            prices, ["LMT", "MISSING_ASSET"], index.min(), index.max(), min_coverage=0.9, min_observations=5
        )
