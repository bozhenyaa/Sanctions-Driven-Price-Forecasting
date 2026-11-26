"""Event study: how did each asset move around each sanctions event?

For every (event, asset):
  1. Fit a 'normal return' model on an estimation window well before the event
     (market model: asset return = alpha + beta * benchmark return; commodities
     use a constant-mean model because they have no natural benchmark).
  2. Abnormal return = actual return - normal return.
  3. CAR (cumulative abnormal return) = sum of abnormal returns over a window,
     e.g. (0, 1) = event day and the next day.

The sign of the average CAR answers 'good or bad, for which asset'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def benchmark_for(asset: str):
    return config.BENCHMARK_FOR.get(asset, config.BENCHMARK_FOR["default"])


def run_event_study(aligned: pd.DataFrame, prices: pd.DataFrame, windows=None, est=None,
                    min_obs: int | None = None) -> pd.DataFrame:
    """CAR for every (event, asset, window). `aligned` comes from events.align_events()."""
    windows = windows or config.CAR_WINDOWS
    est = est or config.EST_WINDOW
    min_obs = min_obs or config.MIN_EST_OBS
    rets = prices.pct_change()
    out = []

    for asset, grp in aligned.groupby("asset"):
        s = rets[asset].dropna()
        bench_name = benchmark_for(asset)
        b = rets[bench_name].reindex(s.index) if bench_name and bench_name in rets else None

        for r in grp.itertuples():
            if pd.isna(r.event_day) or r.event_day not in s.index:
                continue
            i = s.index.get_loc(r.event_day)
            lo, hi = max(i + est[0], 0), i + est[1]
            y = s.iloc[lo:hi]
            if b is not None:
                x = b.iloc[lo:hi]
                mask = x.notna() & y.notna()
                if mask.sum() < min_obs:
                    continue
                beta, alpha = np.polyfit(x[mask], y[mask], 1)
            else:
                if len(y) < min_obs:
                    continue
                beta, alpha = 0.0, float(y.mean())

            for a_, b_ in windows:
                j0, j1 = i + a_, i + b_
                if j0 < 0 or j1 >= len(s):
                    car = np.nan
                else:
                    w = s.iloc[j0:j1 + 1]
                    bw = b.iloc[j0:j1 + 1] if b is not None else 0.0
                    ab = w - (alpha + beta * bw)
                    car = float(ab.sum()) if np.all(np.isfinite(ab)) else np.nan
                out.append({"event_id": r.event_id, "asset": asset, "event_day": r.event_day,
                            "window": f"[{a_},{b_}]", "car": car, "beta": beta, "alpha": alpha})
    return pd.DataFrame(out, columns=["event_id", "asset", "event_day", "window", "car", "beta", "alpha"])


def attach_event_info(cars: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    cols = ["event_id", "authority", "date", "title", "direction", "sector_tags", "n_designated"]
    return cars.merge(events[cols], on="event_id", how="left")


def summarize_cars(cars: pd.DataFrame, by=("asset", "direction", "window")) -> pd.DataFrame:
    """Average CAR with a simple cross-event t-statistic.

    Events falling on the same trading day give identical CARs, so they are
    counted once (otherwise the sample size is overstated).
    """
    d = cars.dropna(subset=["car"]).copy()
    d = d.drop_duplicates(subset=[c for c in ("asset", "event_day", "direction", "window", "sector") if c in d.columns])
    g = d.groupby(list(by))["car"]
    out = g.agg(n="count", mean_car="mean", median_car="median", std_car="std").reset_index()
    out["pct_positive"] = g.apply(lambda x: (x > 0).mean()).values
    out["t_stat"] = out["mean_car"] / (out["std_car"] / np.sqrt(out["n"]))
    out["mean_car_pct"] = (100 * out["mean_car"]).round(3)
    return out.round({"median_car": 5, "std_car": 5, "pct_positive": 3, "t_stat": 2})


def explode_sectors(cars: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, sector) so CARs can be summarised by sector ('energy' vs 'defence')."""
    d = cars.copy()
    d["sector"] = d["sector_tags"].fillna("").apply(lambda s: [x for x in s.split(";") if x] or ["unspecified"])
    return d.explode("sector")
