"""Reusable GDELT news cleaning and daily-feature construction.

The rules mirror ``DM&ML_Prueba1_un_mes.ipynb``: BigQuery GKG exports are
deduplicated by URL, records below 100 words are removed, the seven V2Tone
values are converted to numbers, and GDELT UTC timestamps are converted to
New York time.  News at or after the market close is made available on the
following calendar day, so model features cannot see after-close articles.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


TONE_COLUMNS = (
    "tone", "positive", "negative", "polarity", "activity_density",
    "self_group_density", "word_count",
)

# Query filters documented in the DM&ML notebook (duplicates removed and the
# notebook's ``aljazeera.coom`` typo corrected).
DEFAULT_SOURCES = (
    "apnews.com", "dw.com", "euronews.com", "marketwatch.com",
    "theguardian.com", "bbc.co.uk", "bbc.com", "reuters.com",
    "france24.com", "handelsblatt.com", "aljazeera.com", "politico.eu",
    "ft.com", "bloomberg.com",
)
DEFAULT_THEMES = (
    "SANCTIONS", "MILITARY", "ARMEDCONFLICT", "ENV_OIL", "ENV_NATURALGAS",
    "ECON_OILPRICE", "WB_539_OIL_AND_GAS_POLICY_STRATEGY_AND_INSTITUTIONS",
    "TAX_WEAPONS_GUN", "TAX_WEAPONS_BOMB", "WB_549_OIL_AND_GAS_SYSTEMS",
    "POLITICAL_TURMOIL",
)


def _unique(values: Sequence[str] | None) -> list[str]:
    return list(dict.fromkeys(str(value).strip() for value in (values or ()) if str(value).strip()))


def theme_flag_name(theme: str) -> str:
    """Map a GDELT theme to a stable boolean feature name."""
    return "is_" + re.sub(r"[^a-z0-9]+", "_", str(theme).lower()).strip("_")


def _normalise_source(value: object) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    if "://" in value:
        value = urlparse(value).netloc or value
    return value.removeprefix("www.").split("/")[0]


def _theme_present(themes: pd.Series, theme: str) -> pd.Series:
    """Match a theme token, rather than a substring in another GDELT theme."""
    pattern = rf"(?:^|;)\s*{re.escape(theme)}(?:,|;|$)"
    return themes.fillna("").astype("string").str.contains(pattern, case=False, regex=True, na=False)


def _parse_gkg_dates(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(
        text.str.extract(r"(\d{14})", expand=False),
        format="%Y%m%d%H%M%S", utc=True, errors="coerce",
    )


def _empty_articles(themes: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "article_id", "source", "url", "themes", "ts_utc", "ts_ny", "available_date",
        *TONE_COLUMNS, "original_english", *(theme_flag_name(t) for t in themes),
    ])


def _empty_daily(themes: Sequence[str]) -> pd.DataFrame:
    columns = [
        "date", "news_count", "news_source_count", "news_tone", "sentiment",
        "news_positive", "news_negative", "news_polarity", "news_activity_density",
        "news_self_group_density", "news_word_count", "news_english_share",
    ]
    for theme in themes:
        label = theme_flag_name(theme).removeprefix("is_")
        columns += [f"news_{label}_count", f"news_{label}_share"]
    return pd.DataFrame(columns=columns)


def clean_gdelt_articles(
    raw: pd.DataFrame,
    sources: Sequence[str] | None = None,
    themes: Sequence[str] | None = None,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    min_words: int = 100,
    require_any_theme: bool = True,
) -> pd.DataFrame:
    """Create a clean article-level table from a GDELT BigQuery CSV export.

    ``sources=None`` and ``themes=None`` use the choices in the team's DM&ML
    notebook. ``available_date`` is a timezone-naive New York date; the caller
    should roll weekends/holidays to each asset's next actual trading date.
    """
    if not 0 <= int(close_hour) <= 23:
        raise ValueError("close_hour must be between 0 and 23")
    if min_words < 0:
        raise ValueError("min_words must not be negative")
    selected_sources = _unique(DEFAULT_SOURCES if sources is None else sources)
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    if raw.empty:
        return _empty_articles(selected_themes)

    required = {"DATE", "V2Tone", "V2Themes", "SourceCommonName", "DocumentIdentifier"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"GDELT export is missing required columns: {', '.join(missing)}")

    tone = raw["V2Tone"].fillna("").astype("string").str.split(",", n=6, expand=True)
    tone = tone.reindex(columns=range(len(TONE_COLUMNS)))
    tone.columns = list(TONE_COLUMNS)
    tone = tone.apply(pd.to_numeric, errors="coerce")

    article_id = raw.get("GKGRECORDID", pd.Series(pd.NA, index=raw.index)).astype("string")
    themes_raw = raw["V2Themes"].astype("string")
    ts_utc = _parse_gkg_dates(raw["DATE"])
    articles = pd.DataFrame({
        "article_id": article_id,
        "source": raw["SourceCommonName"].map(_normalise_source).astype("string"),
        "url": raw["DocumentIdentifier"].astype("string").str.strip(),
        "themes": themes_raw,
        "ts_utc": ts_utc,
        "ts_ny": ts_utc.dt.tz_convert(market_tz),
    }, index=raw.index)
    articles = pd.concat([articles, tone], axis=1)
    translation = raw.get("TranslationInfo", pd.Series(pd.NA, index=raw.index))
    articles["original_english"] = translation.isna() | translation.astype("string").str.strip().eq("")

    flags: dict[str, pd.Series] = {}
    for theme in selected_themes:
        flags[theme_flag_name(theme)] = _theme_present(themes_raw, theme)
    articles = pd.concat([articles, pd.DataFrame(flags, index=raw.index)], axis=1)

    valid = articles["ts_utc"].notna() & articles["word_count"].ge(min_words)
    if selected_sources:
        valid &= articles["source"].isin(selected_sources)
    if require_any_theme and flags:
        valid &= pd.DataFrame(flags, index=raw.index).any(axis=1)
    articles = articles.loc[valid].copy()

    # Do not collapse every missing URL into one article: GKG id is a useful
    # fallback, and source-row position is the last-resort unique key.
    fallback = article_id.fillna("").replace("", pd.NA)
    fallback = fallback.fillna(pd.Series([f"row-{i}" for i in range(len(raw))], index=raw.index))
    dedupe_key = articles["url"].mask(
        articles["url"].isna() | articles["url"].eq(""),
        "gkg:" + fallback.loc[articles.index].astype("string"),
    )
    articles["_dedupe_key"] = dedupe_key
    articles = articles.drop_duplicates("_dedupe_key", keep="first").drop(columns="_dedupe_key")

    local_naive = articles["ts_ny"].dt.tz_localize(None)
    articles["available_date"] = local_naive.dt.normalize()
    # At the close is treated as unavailable for that closing-price feature.
    articles.loc[local_naive.dt.hour.ge(int(close_hour)), "available_date"] += pd.Timedelta(days=1)
    return articles.sort_values(["available_date", "ts_ny", "url"], kind="stable").reset_index(drop=True)


def aggregate_daily_news(articles: pd.DataFrame, themes: Sequence[str] | None = None) -> pd.DataFrame:
    """Aggregate article-level GDELT data into daily news features.

    The ``sentiment`` column is retained as an alias for ``news_tone`` so old
    model configurations remain usable.  Counts and shares are both emitted to
    make coverage changes over time observable to the model.
    """
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    if articles.empty:
        return _empty_daily(selected_themes)
    required = {"available_date", "source", "tone", "positive", "negative", "polarity",
                "activity_density", "self_group_density", "word_count", "original_english"}
    missing = sorted(required - set(articles.columns))
    if missing:
        raise ValueError(f"Clean news table is missing required columns: {', '.join(missing)}")

    data = articles.copy()
    data["available_date"] = pd.to_datetime(data["available_date"], errors="coerce").dt.normalize()
    data = data.loc[data["available_date"].notna()].copy()
    if data.empty:
        return _empty_daily(selected_themes)
    grouped = data.groupby("available_date", sort=True)
    daily = grouped.agg(
        news_count=("source", "size"), news_source_count=("source", "nunique"),
        news_tone=("tone", "mean"), news_positive=("positive", "mean"),
        news_negative=("negative", "mean"), news_polarity=("polarity", "mean"),
        news_activity_density=("activity_density", "mean"),
        news_self_group_density=("self_group_density", "mean"),
        news_word_count=("word_count", "mean"), news_english_share=("original_english", "mean"),
    )
    daily["sentiment"] = daily["news_tone"]
    for theme in selected_themes:
        flag = theme_flag_name(theme)
        if flag in data:
            label = flag.removeprefix("is_")
            count = grouped[flag].sum().astype(int)
            daily[f"news_{label}_count"] = count
            daily[f"news_{label}_share"] = count / daily["news_count"]
    daily.index.name = "date"
    daily = daily.reset_index()
    base = _empty_daily([]).columns.tolist()
    return daily.reindex(columns=[*base, *(column for column in daily.columns if column not in base)])


def discover_gdelt_csvs(inputs: str | Path | Iterable[str | Path]) -> list[Path]:
    """Find GDELT CSV exports from files, folders, or a mixture of both."""
    values = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    found: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            found.extend(path.rglob("*.csv"))
        elif path.suffix.lower() == ".csv":
            found.append(path)
        else:
            raise ValueError(f"GDELT input must be a CSV file or directory: {path}")
    return sorted(set(found), key=lambda item: str(item).lower())


def load_gdelt_csvs(inputs: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Read all provided exports; an empty directory gives an empty table."""
    files = discover_gdelt_csvs(inputs)
    return pd.concat([pd.read_csv(path, low_memory=False) for path in files], ignore_index=True) if files else pd.DataFrame()


def prepare_gdelt_news(
    inputs: str | Path | Iterable[str | Path], *, sources: Sequence[str] | None = None,
    themes: Sequence[str] | None = None, market_tz: str = "America/New_York",
    close_hour: int = 16, min_words: int = 100, require_any_theme: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn bronze GDELT files into ``(silver_articles, gold_daily_features)``."""
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    raw = load_gdelt_csvs(inputs)
    if raw.empty:
        return _empty_articles(selected_themes), _empty_daily(selected_themes)
    articles = clean_gdelt_articles(raw, sources, selected_themes, market_tz, close_hour, min_words, require_any_theme)
    return articles, aggregate_daily_news(articles, selected_themes)


def write_news_tables(articles: pd.DataFrame, daily: pd.DataFrame, articles_path: str | Path,
                      daily_path: str | Path) -> None:
    """Atomically write silver article and gold daily news tables."""
    for table, destination in ((articles, Path(articles_path)), (daily, Path(daily_path))):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
        table.to_csv(temporary, index=False)
        os.replace(temporary, destination)
