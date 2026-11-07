"""Daily feature table and the 'does news / sanctions add value?' comparison.

Timing rule: every feature at row t only uses information available at the
close of trading day t. The targets are the NEXT day's return (fwd1) and the
return over the next five trading days (fwd5). Train/test is split by time
(never randomly), with a small embargo so overlapping 5-day targets do not leak.

Sentiment input: data/processed/sentiment_daily.csv with columns
    date, sentiment            (one score per day), or
    date, ticker, sentiment    (one score per day and asset)
built from news published up to the close of that day.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

log = logging.getLogger(__name__)

SENTIMENT_COLS = ["sent", "sent_roll3"]
SANCTION_COLS = ["ev_n", "ev_tight", "ev_ease", "ev_designated", "ev_tight_5d", "ev_days_since"]


def load_sentiment(path=None) -> pd.DataFrame | None:
    path = path or config.SENTIMENT_FILE
    try:
        df = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        log.warning("No sentiment file at %s: sentiment models will be skipped.", path)
        return None
    return df


def _event_features(index: pd.DatetimeIndex, ev: pd.DataFrame) -> pd.DataFrame:
    """Sanctions features per trading day for one asset."""
    if ev.empty:
        daily = pd.DataFrame(0.0, index=index, columns=["ev_n", "ev_tight", "ev_ease", "ev_designated"])
    else:
        ev = ev.assign(tightening=ev["tightening"].astype(int), easing=ev["easing"].astype(int),
                       n_designated=ev["n_designated"].fillna(0))
        daily = ev.groupby("event_day").agg(ev_n=("event_id", "count"), ev_tight=("tightening", "sum"),
                                            ev_ease=("easing", "sum"), ev_designated=("n_designated", "sum"))
        daily = daily.reindex(index).fillna(0.0)
    daily["ev_tight_5d"] = daily["ev_tight"].rolling(5, min_periods=1).sum()
    pos = np.arange(len(daily), dtype=float)
    last_event = pd.Series(np.where(daily["ev_n"].values > 0, pos, np.nan), index=index).ffill()
    daily["ev_days_since"] = (pos - last_event.values)
    daily["ev_days_since"] = daily["ev_days_since"].fillna(30).clip(upper=30)
    return daily


def build_panel(prices: pd.DataFrame, aligned_events: pd.DataFrame, sentiment: pd.DataFrame | None,
                start, end, lags: int | None = None) -> pd.DataFrame:
    """Stack all assets into one table (index = date) restricted to [start, end]."""
    lags = lags or config.LAGS
    frames = []
    for asset_type, assets in config.ASSETS.items():
        for asset in assets:
            if asset not in prices.columns:
                continue
            p = prices[asset].dropna()
            r = p.pct_change()
            df = pd.DataFrame({"ret": r})
            for k in range(1, lags + 1):
                df[f"ret_lag{k}"] = r.shift(k)
            df["fwd1"] = r.shift(-1)
            df["fwd5"] = p.shift(-5) / p - 1

            ev = aligned_events[aligned_events["asset"] == asset].dropna(subset=["event_day"])
            df = df.join(_event_features(df.index, ev))

            if sentiment is not None:
                s = sentiment
                if "ticker" in s.columns:
                    s = s[s["ticker"] == asset]
                s = s.groupby("date")["sentiment"].mean()
                df["sent"] = s.reindex(df.index).fillna(0.0)
                df["sent_roll3"] = df["sent"].rolling(3, min_periods=1).mean()
            df["asset"], df["asset_type"] = asset, asset_type
            frames.append(df.loc[pd.Timestamp(start):pd.Timestamp(end)])
    panel = pd.concat(frames)
    return panel.dropna(subset=["ret", f"ret_lag{lags}", "fwd1"])


def feature_sets(panel: pd.DataFrame, lags: int | None = None) -> dict[str, list[str]]:
    lags = lags or config.LAGS
    price = [f"ret_lag{k}" for k in range(1, lags + 1)]
    sets = {"price_only": price, "price+sanctions": price + SANCTION_COLS}
    if "sent" in panel.columns:
        sets["price+sentiment"] = price + SENTIMENT_COLS
        sets["price+sentiment+sanctions"] = price + SENTIMENT_COLS + SANCTION_COLS
    return sets


def evaluate(panel: pd.DataFrame, horizons=None, train_frac: float | None = None) -> pd.DataFrame:
    """Compare feature sets on a time-based split, separately for each asset group."""
    horizons = horizons or config.HORIZONS
    train_frac = train_frac or config.TRAIN_FRAC
    rows = []
    for group, gdf in panel.groupby("asset_type"):
        dates = np.sort(gdf.index.unique())
        n_tr = int(len(dates) * train_frac)
        if n_tr < 3 or n_tr >= len(dates):
            log.warning("Group %s has too few dates for a split (%d).", group, len(dates))
            continue
        for h in horizons:
            target = f"fwd{h}"
            d = gdf.dropna(subset=[target])
            train = d[d.index < dates[max(n_tr - h, 0)]]   # embargo: drop the last h training days
            test = d[d.index >= dates[n_tr]]
            if len(train) < 10 or len(test) < 3:
                continue
            y_tr_cls, y_te_cls = (train[target] > 0).astype(int), (test[target] > 0).astype(int)
            majority = int(y_tr_cls.mean() >= 0.5)
            for name, cols in feature_sets(panel).items():
                row = {"group": group, "horizon": h, "feature_set": name,
                       "n_train": len(train), "n_test": len(test),
                       "majority_acc": round(float((y_te_cls == majority).mean()), 3)}
                if y_tr_cls.nunique() == 2:
                    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                    clf.fit(train[cols], y_tr_cls)
                    row["acc"] = round(float((clf.predict(test[cols]) == y_te_cls).mean()), 3)
                    if y_te_cls.nunique() == 2:
                        row["auc"] = round(float(roc_auc_score(y_te_cls, clf.predict_proba(test[cols])[:, 1])), 3)
                reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                reg.fit(train[cols], train[target])
                pred = reg.predict(test[cols])
                row["rmse"] = round(float(np.sqrt(np.mean((test[target] - pred) ** 2))), 5)
                row["rmse_predict_zero"] = round(float(np.sqrt(np.mean(test[target] ** 2))), 5)
                row["dir_acc"] = round(float((np.sign(pred) == np.sign(test[target])).mean()), 3)
                row["note"] = "tiny test sample: indicative only" if len(test) < 30 else ""
                rows.append(row)
    return pd.DataFrame(rows)
