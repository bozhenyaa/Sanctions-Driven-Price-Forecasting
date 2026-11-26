"""Offline checks for the GDELT transformations used by the forecasting model."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.news import aggregate_daily_news, clean_gdelt_articles  # noqa: E402


def _raw_gdelt() -> pd.DataFrame:
    """Small fixture in the same shape exported by the DM&ML BigQuery query."""
    return pd.DataFrame(
        {
            "GKGRECORDID": ["a", "b", "duplicate-a", "too-short", "wrong-source", "wrong-theme"],
            # 19:00 UTC is 14:00 New York in March 2022; 22:00 UTC is after
            # the NYSE close and must not become a same-session feature.
            "DATE": [20220301190000, 20220301220000, 20220301230000, 20220301190000, 20220301190000, 20220301190000],
            "SourceCommonName": ["Reuters.com", "reuters.com", "reuters.com", "reuters.com", "example.com", "reuters.com"],
            "DocumentIdentifier": [
                "https://example.test/a",
                "https://example.test/b",
                "https://example.test/a",
                "https://example.test/short",
                "https://example.test/not-allowed",
                "https://example.test/not-selected-theme",
            ],
            "V2Themes": [
                "SANCTIONS,10;ENV_OIL,12",
                "MILITARY,10",
                "SANCTIONS,10",
                "SANCTIONS,10",
                "SANCTIONS,10",
                "SPORTS,10",
            ],
            "V2Tone": [
                "2.0,3.0,1.0,4.0,5.0,6.0,150",
                "-1.0,1.0,3.0,-2.0,5.0,6.0,120",
                "9.0,1.0,1.0,1.0,1.0,1.0,200",
                "0,0,0,0,0,0,99",
                "0,0,0,0,0,0,200",
                "0,0,0,0,0,0,200",
            ],
            "TranslationInfo": [pd.NA, "", pd.NA, pd.NA, pd.NA, pd.NA],
        }
    )


def test_clean_gdelt_articles_applies_notebook_filters_and_close_cutoff():
    articles = clean_gdelt_articles(
        _raw_gdelt(),
        sources=["reuters.com"],
        themes=["SANCTIONS", "MILITARY", "ENV_OIL"],
        close_hour=16,
    )

    # Same URL is deduplicated; short fragments, sources outside the notebook
    # whitelist, and rows outside its selected themes are removed.
    assert list(articles["url"]) == ["https://example.test/a", "https://example.test/b"]
    assert articles["word_count"].tolist() == [150.0, 120.0]
    assert articles["tone"].tolist() == [2.0, -1.0]
    assert articles.loc[0, "is_sanctions"]
    assert articles.loc[0, "is_env_oil"]
    assert articles.loc[1, "is_military"]

    # An article at 17:00 New York is only available for the following
    # trading session, preventing look-ahead in a close-to-close forecast.
    assert articles.loc[0, "available_date"] == pd.Timestamp("2022-03-01")
    assert articles.loc[1, "available_date"] == pd.Timestamp("2022-03-02")
    assert str(articles.loc[0, "ts_ny"].tz) == "America/New_York"


def test_daily_news_features_are_aggregated_by_available_not_publication_date():
    articles = clean_gdelt_articles(
        _raw_gdelt(),
        sources=["reuters.com"],
        themes=["SANCTIONS", "MILITARY", "ENV_OIL"],
        close_hour=16,
    )
    daily = aggregate_daily_news(articles, themes=["SANCTIONS", "MILITARY", "ENV_OIL"])

    assert list(daily["date"]) == [pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02")]
    assert daily["news_count"].tolist() == [1, 1]
    assert daily["news_tone"].tolist() == [2.0, -1.0]
    # `sentiment` remains available as a compatibility alias for existing
    # model code, while the explicit GDELT columns retain their provenance.
    assert daily["sentiment"].tolist() == daily["news_tone"].tolist()
    assert daily["news_sanctions_count"].tolist() == [1, 0]
    assert daily["news_military_count"].tolist() == [0, 1]
