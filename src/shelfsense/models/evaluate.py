"""Walk-forward evaluation utilities and forecasting metrics.

Splits are time-based: the last ``horizon * folds`` days form the test region, and
each expanding-window fold trains only on days strictly before its test window — so
nothing leaks backward in time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def time_splits(dates: pd.Series, horizon: int, folds: int):
    """Yield (train_days, test_days) arrays for each expanding-window fold."""
    days = np.sort(pd.unique(np.asarray(dates)))
    n = len(days)
    test_start = n - horizon * folds
    if test_start <= 0:
        raise ValueError(f"need > {horizon * folds} distinct days, have {n}")
    for k in range(folds):
        s = test_start + k * horizon
        yield days[:s], days[s : s + horizon]


def make_masks(dates: pd.Series, horizon: int, folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Precompute boolean (train_mask, test_mask) pairs aligned to ``dates``."""
    masks = []
    for train_days, test_days in time_splits(dates, horizon, folds):
        masks.append((dates.isin(train_days).to_numpy(), dates.isin(test_days).to_numpy()))
    return masks


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def bias(y, p) -> float:
    return float(np.mean(np.asarray(p, float) - np.asarray(y, float)))


def summarize(results: list[dict]) -> pd.DataFrame:
    """Mean metrics per model + MAE ratio vs the seasonal-naive baseline (<1 beats it)."""
    df = pd.DataFrame(results)
    g = df.groupby("model", as_index=False).agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"), bias=("bias", "mean")
    )
    snaive = g.loc[g["model"] == "seasonal_naive", "mae"]
    base = float(snaive.iloc[0]) if len(snaive) else np.nan
    g["rel_mae_vs_snaive"] = (g["mae"] / base).round(3)
    return g.sort_values("rmse").reset_index(drop=True)
