"""Leakage-safe market, sanctions, and GDELT-news features.

The GDELT input is the daily gold table created from the BigQuery export used
in ``DM&ML_Prueba1_un_mes.ipynb``.  Its dates represent *availability* at the
New York close: after-close and non-trading-day news are mapped to the next
trading day for each asset here.  Thus a row at day ``t`` never uses news that
became available after the close used to calculate its price feature.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


log = logging.getLogger(__name__)

# ``sent`` remains a compatibility alias for GDELT V2Tone.  All active news
# features originate in the GDELT daily table; no external lexicon is used.
SENTIMENT_COLS = ["sent", "sent_roll3"]
GDELT_BASE_COLS = [
    "news_count", "news_source_count", "news_tone", "news_positive", "news_negative",
    "news_polarity", "news_activity_density", "news_self_group_density", "news_word_count",
    "news_english_share", "news_sanctions_share", "news_military_share",
    "news_armedconflict_share", "news_env_oil_share", "news_env_naturalgas_share",
]
NEWS_COLS = [*SENTIMENT_COLS, *GDELT_BASE_COLS, "news_count_roll3", "news_tone_roll3"]
NEWS_COVERAGE_COLS = ["news_coverage_observed", "news_coverage_masked", "news_coverage_run_days"]
SANCTION_COLS = ["ev_n", "ev_tight", "ev_ease", "ev_designated", "ev_tight_5d", "ev_days_since"]


def load_news_features(path: str | Path | None = None) -> pd.DataFrame | None:
    """Load gold daily GDELT features or a legacy ``date, sentiment`` table.

    The standard path is ``data/gold/news/news_daily.csv``.  A ``ticker``
    column remains supported for an externally curated asset-specific series.
    """
    path = Path(path or config.GOLD_NEWS)
    try:
        news = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        log.warning("No daily GDELT/news file at %s: news models will be skipped.", path)
        return None
    if "date" not in news.columns:
        raise ValueError(f"News feature file must contain a date column: {path}")
    if not ({"sentiment", "news_tone", "sent"} & set(news.columns)):
        raise ValueError(f"News feature file needs sentiment, sent, or news_tone: {path}")
    news["date"] = pd.to_datetime(news["date"], errors="coerce").dt.normalize()
    news = news.loc[news["date"].notna()].copy()
    return news


def load_sentiment(path: str | Path | None = None) -> pd.DataFrame | None:
    """Compatibility alias for callers that still use the old function name."""
    return load_news_features(path)


def _event_features(index: pd.DatetimeIndex, events: pd.DataFrame) -> pd.DataFrame:
    """Sanctions features per trading day for one asset."""
    if events.empty:
        daily = pd.DataFrame(0.0, index=index, columns=["ev_n", "ev_tight", "ev_ease"])
    else:
        events = events.assign(
            tightening=events["tightening"].astype(int),
            easing=events["easing"].astype(int),
        )
        aggregations = {
            "ev_n": ("event_id", "count"),
            "ev_tight": ("tightening", "sum"),
            "ev_ease": ("easing", "sum"),
        }
        # A missing designation count means "not collected", not zero.  Only
        # model the count when every event in this asset's feature input has a
        # recorded value (normally after a deliberate --deep source refresh).
        if "n_designated" in events and events["n_designated"].notna().all():
            aggregations["ev_designated"] = ("n_designated", "sum")
        daily = events.groupby("event_day").agg(**aggregations)
        daily = daily.reindex(index).fillna(0.0)
    daily["ev_tight_5d"] = daily["ev_tight"].rolling(5, min_periods=1).sum()
    positions = np.arange(len(daily), dtype=float)
    last_event = pd.Series(np.where(daily["ev_n"].values > 0, positions, np.nan), index=index).ffill()
    daily["ev_days_since"] = (positions - last_event.values)
    daily["ev_days_since"] = daily["ev_days_since"].fillna(30).clip(upper=30)
    return daily


def _aggregate_news_by_date(news: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate source rows while respecting count vs. score fields."""
    data = news.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data.loc[data["date"].notna()].copy()
    if data.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    numeric = [
        column for column in data.columns
        if column not in {"date", "ticker"} and pd.api.types.is_numeric_dtype(data[column])
    ]
    # CSV columns may have been read as text in a user-provided legacy file.
    for column in data.columns:
        if column in {"date", "ticker"} or column in numeric:
            continue
        coerced = pd.to_numeric(data[column], errors="coerce")
        if coerced.notna().any():
            data[column] = coerced
            numeric.append(column)
    if not numeric:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    aggregations = {
        column: (
            "max" if column in {"news_coverage_masked", "news_coverage_run_days"}
            else "sum" if column.endswith("_count")
            else "mean"
        )
        for column in numeric
    }
    return data.groupby("date", sort=True).agg(aggregations)


def _align_news_to_trading_days(index: pd.DatetimeIndex, news: pd.DataFrame | None,
                                 asset: str) -> pd.DataFrame:
    """Map available calendar dates to an asset's next actual trading session."""
    empty = pd.DataFrame(0.0, index=index, columns=GDELT_BASE_COLS)
    for column in NEWS_COVERAGE_COLS:
        empty[column] = False if column != "news_coverage_run_days" else 0
    if news is None or news.empty or index.empty:
        empty["sent"] = 0.0
        empty["sent_roll3"] = 0.0
        empty["news_count_roll3"] = 0.0
        empty["news_tone_roll3"] = 0.0
        return empty

    selected = news.copy()
    if "ticker" in selected.columns:
        selected = selected[selected["ticker"].astype(str).str.upper() == asset.upper()]
    daily = _aggregate_news_by_date(selected)
    if daily.empty:
        empty["sent"] = 0.0
        empty["sent_roll3"] = 0.0
        empty["news_count_roll3"] = 0.0
        empty["news_tone_roll3"] = 0.0
        return empty

    valid = daily.index.searchsorted(index.min(), side="left")
    daily = daily.iloc[valid:]
    positions = index.searchsorted(daily.index, side="left")
    usable = positions < len(index)
    daily = daily.iloc[usable].copy()
    daily.index = index[positions[usable]]
    # Weekend/holiday news and any same-session source rows now share one
    # trading date. Counts add up; all other GDELT metrics remain means.
    aggregations = {
        column: (
            "max" if column in {"news_coverage_masked", "news_coverage_run_days"}
            else "sum" if column.endswith("_count")
            else "mean"
        )
        for column in daily.columns
    }
    daily = daily.groupby(level=0, sort=True).agg(aggregations)

    aligned = empty.copy()
    if "news_coverage_masked" in daily:
        masked = daily["news_coverage_masked"].reindex(index).fillna(0).astype(float).gt(0)
    else:
        masked = pd.Series(False, index=index)
    aligned["news_coverage_masked"] = masked
    if "news_coverage_observed" in daily:
        aligned["news_coverage_observed"] = daily["news_coverage_observed"].reindex(index).fillna(0).astype(float).gt(0)
    if "news_coverage_run_days" in daily:
        aligned["news_coverage_run_days"] = daily["news_coverage_run_days"].reindex(index).fillna(0)
    for column in GDELT_BASE_COLS:
        if column in daily:
            values = daily[column].reindex(index)
            aligned[column] = values.where(masked, values.fillna(0.0))
    # Daily GDELT output calls the tone ``sentiment`` for compatibility.  A
    # user-created legacy daily file may instead call it ``sent``.
    sentiment_col = next((column for column in ("sent", "sentiment", "news_tone") if column in daily), None)
    if sentiment_col:
        sentiment = daily[sentiment_col].reindex(index)
        aligned["sent"] = sentiment.where(masked, sentiment.fillna(0.0))
    else:
        aligned["sent"] = np.nan if masked.any() else 0.0
    # Require a fully observed lookback: a rolling aggregate that spans a
    # source outage must remain missing rather than compressing the outage to
    # a zero-news observation.
    aligned["sent_roll3"] = aligned["sent"].rolling(3, min_periods=3).mean()
    aligned["news_count_roll3"] = aligned["news_count"].rolling(3, min_periods=3).sum()
    aligned["news_tone_roll3"] = aligned["news_tone"].rolling(3, min_periods=3).mean()
    return aligned


def build_panel(prices: pd.DataFrame, aligned_events: pd.DataFrame, news: pd.DataFrame | None,
                start, end, lags: int | None = None) -> pd.DataFrame:
    """Stack retained assets into a date-indexed, model-ready gold panel.

    When news features are supplied, the whole panel is restricted to the
    observed news-data window.  This prevents dates before the corpus begins
    (or after it ends) from being mistaken for legitimate zero-news days and
    keeps every ablation on the same evaluation sample.
    """
    lags = lags or config.LAGS
    frames = []
    panel_start, panel_end = pd.Timestamp(start), pd.Timestamp(end)
    if news is not None and not news.empty and "date" in news.columns:
        news_dates = pd.to_datetime(news["date"], errors="coerce").dropna().dt.normalize()
        if not news_dates.empty:
            panel_start = max(panel_start, news_dates.min())
            panel_end = min(panel_end, news_dates.max())
    if panel_end < panel_start:
        return pd.DataFrame()
    # A legacy `date, sentiment` file remains supported, but should not be
    # labelled as a full GDELT ablation simply because zero-filled columns were
    # added for alignment.
    has_gdelt_features = news is not None and any(column in news.columns for column in GDELT_BASE_COLS)
    for asset_type, assets in config.ASSETS.items():
        for asset in assets:
            if asset not in prices.columns:
                continue
            series = prices[asset].dropna()
            returns = series.pct_change(fill_method=None)
            frame = pd.DataFrame({"ret": returns})
            for lag in range(1, lags + 1):
                frame[f"ret_lag{lag}"] = returns.shift(lag)
            frame["fwd1"] = returns.shift(-1)
            frame["fwd5"] = series.shift(-5) / series - 1

            events = aligned_events[aligned_events["asset"] == asset].dropna(subset=["event_day"])
            frame = frame.join(_event_features(frame.index, events))
            if news is not None:
                aligned_news = _align_news_to_trading_days(frame.index, news, asset)
                columns = [*NEWS_COLS, *NEWS_COVERAGE_COLS] if has_gdelt_features else SENTIMENT_COLS
                frame = frame.join(aligned_news[columns])
            frame["asset"], frame["asset_type"] = asset, asset_type
            frames.append(frame.loc[panel_start:panel_end])
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames)
    return panel.dropna(subset=["ret", f"ret_lag{lags}", "fwd1"])


def feature_sets(panel: pd.DataFrame, lags: int | None = None) -> dict[str, list[str]]:
    """Feature-set ablations, retaining old sentiment labels for comparability."""
    lags = lags or config.LAGS
    price = [f"ret_lag{lag}" for lag in range(1, lags + 1)]
    sanctions = [column for column in SANCTION_COLS if column in panel.columns]
    sets = {"price_only": price, "price+sanctions": price + sanctions}
    if set(SENTIMENT_COLS).issubset(panel.columns):
        sets["price+sentiment"] = price + SENTIMENT_COLS
        sets["price+sentiment+sanctions"] = price + SENTIMENT_COLS + sanctions
    rich_news = [column for column in NEWS_COLS if column in panel.columns]
    # At least one GDELT-specific feature beyond the legacy sentiment pair.
    if any(column.startswith("news_") for column in rich_news):
        sets["price+gdelt_news"] = price + rich_news
        sets["price+gdelt_news+sanctions"] = price + rich_news + sanctions
    return sets


def evaluate(panel: pd.DataFrame, horizons=None, train_frac: float | None = None) -> pd.DataFrame:
    """Compare feature sets chronologically, with an embargo for overlapping targets."""
    horizons = horizons or config.HORIZONS
    train_frac = train_frac or config.TRAIN_FRAC
    rows = []
    for group, group_frame in panel.groupby("asset_type"):
        dates = np.sort(group_frame.index.unique())
        n_train_dates = int(len(dates) * train_frac)
        if n_train_dates < 3 or n_train_dates >= len(dates):
            log.warning("Group %s has too few dates for a split (%d).", group, len(dates))
            continue
        for horizon in horizons:
            target = f"fwd{horizon}"
            data = group_frame.dropna(subset=[target])
            train = data[data.index < dates[max(n_train_dates - horizon, 0)]]
            test = data[data.index >= dates[n_train_dates]]
            if len(train) < 10 or len(test) < 3:
                continue
            y_train_class, y_test_class = (train[target] > 0).astype(int), (test[target] > 0).astype(int)
            majority = int(y_train_class.mean() >= 0.5)
            for name, columns in feature_sets(panel).items():
                row = {
                    "group": group, "horizon": horizon, "feature_set": name,
                    "n_train": len(train), "n_test": len(test),
                    "majority_acc": round(float((y_test_class == majority).mean()), 3),
                }
                if y_train_class.nunique() == 2:
                    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                    classifier.fit(train[columns], y_train_class)
                    row["acc"] = round(float((classifier.predict(test[columns]) == y_test_class).mean()), 3)
                    if y_test_class.nunique() == 2:
                        row["auc"] = round(float(roc_auc_score(y_test_class, classifier.predict_proba(test[columns])[:, 1])), 3)
                regressor = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                regressor.fit(train[columns], train[target])
                prediction = regressor.predict(test[columns])
                row["rmse"] = round(float(np.sqrt(np.mean((test[target] - prediction) ** 2))), 5)
                row["rmse_predict_zero"] = round(float(np.sqrt(np.mean(test[target] ** 2))), 5)
                row["dir_acc"] = round(float((np.sign(prediction) == np.sign(test[target])).mean()), 3)
                row["note"] = "tiny test sample: indicative only" if len(test) < 30 else ""
                rows.append(row)
    return pd.DataFrame(rows)
