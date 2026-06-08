"""Leakage-free feature engineering for the demand panel.

All history-derived features (lags, rolling stats) are computed **within** each
(store, item) series and shifted so a row at date *t* never sees its own or any
future target. This is what keeps walk-forward validation honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.holidays import holiday_frame
from ..data.weather import get_weather

DEFAULT_LAGS = (1, 7, 14, 28)
DEFAULT_ROLLS = (7, 28)
CAT_FEATURES = ["store_id", "item_id", "dept", "dow", "month"]
TARGET = "units"


@dataclass
class FeatureSpec:
    feature_cols: list[str]
    cat_cols: list[str]
    target: str = TARGET
    extra_cols: list[str] = field(default_factory=list)  # carried for eval (date, demand_true, ...)


def _add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"].dt
    df["dow"] = d.dayofweek
    df["month"] = d.month
    df["day"] = d.day
    df["weekofyear"] = d.isocalendar().week.astype(int)
    df["is_weekend"] = (d.dayofweek >= 5).astype(int)
    df["is_month_start"] = d.is_month_start.astype(int)
    df["is_month_end"] = d.is_month_end.astype(int)
    doy = d.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def _group_roll(series: pd.Series, keys: list[pd.Series], window: int, op: str,
                min_periods: int) -> pd.Series:
    """Rolling aggregate within each group, realigned to the original index."""
    rolled = getattr(series.groupby(keys).rolling(window, min_periods=min_periods), op)()
    return rolled.reset_index(level=[0, 1], drop=True)


def _add_lags_rolls(df: pd.DataFrame, lags: tuple[int, ...], rolls: tuple[int, ...]) -> list[str]:
    cols: list[str] = []
    gu = df.groupby(["store_id", "item_id"], observed=True)["units"]
    for lag in lags:
        c = f"lag_{lag}"
        df[c] = gu.shift(lag)
        cols.append(c)

    shifted = gu.shift(1)  # shift first → rolling never includes the current day
    keys = [df["store_id"], df["item_id"]]
    for win in rolls:
        for op, mp in (("mean", 1), ("max", 1), ("std", 2)):
            c = f"r{op}_{win}"
            df[c] = _group_roll(shifted, keys, win, op, mp)
            cols.append(c)
    return cols


def _add_price(df: pd.DataFrame) -> list[str]:
    df["log_price"] = np.log(df["price"].clip(lower=0.01))
    shifted_price = df.groupby(["store_id", "item_id"], observed=True)["price"].shift(1)
    ref = _group_roll(shifted_price, [df["store_id"], df["item_id"]], 28, "mean", 1)
    df["price_ratio_28"] = (df["price"] / ref.replace(0, np.nan)).fillna(1.0)
    return ["log_price", "price_ratio_28", "on_promo"]


def build_features(
    panel: pd.DataFrame,
    weather: pd.DataFrame | None = None,
    holidays: pd.DataFrame | None = None,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolls: tuple[int, ...] = DEFAULT_ROLLS,
) -> tuple[pd.DataFrame, FeatureSpec]:
    """Return (feature_frame, spec). Row count is preserved; early lags are NaN."""
    df = panel.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    start, end = df["date"].min().date(), df["date"].max().date()

    if weather is None:
        weather, _ = get_weather(start, end)
    if holidays is None:
        holidays = holiday_frame(start, end)
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])
    holidays = holidays.copy()
    holidays["date"] = pd.to_datetime(holidays["date"])

    df = df.merge(weather[["date", "temp_c", "precip_mm"]], on="date", how="left")
    df = df.merge(holidays[["date", "is_holiday"]], on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)

    df = _add_calendar(df)
    lag_cols = _add_lags_rolls(df, lags, rolls)
    price_cols = _add_price(df)

    calendar_cols = ["dow", "month", "day", "weekofyear", "is_weekend",
                     "is_month_start", "is_month_end", "doy_sin", "doy_cos"]
    weather_cols = ["temp_c", "precip_mm", "is_holiday"]
    feature_cols = calendar_cols + lag_cols + price_cols + weather_cols + ["store_id", "item_id", "dept"]

    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")

    extra = [c for c in ["demand_true", "is_anomaly", "stockout"] if c in df.columns]
    spec = FeatureSpec(feature_cols=feature_cols, cat_cols=CAT_FEATURES, extra_cols=["date"] + extra)
    return df, spec


HIGH_CARD = ("store_id", "item_id", "dept")


def numeric_matrix(
    fdf: pd.DataFrame, spec: FeatureSpec, keep: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """All-numeric feature frame for models that reject categoricals/NaN (SMOTE, IsolationForest).

    Drops the high-cardinality categoricals, int-codes dow/month, and drops rows with
    any NaN feature. ``keep`` columns (targets, date) ride along untouched.
    """
    num = [c for c in spec.feature_cols if c not in HIGH_CARD]
    work = fdf[num + keep].copy()
    for c in ("dow", "month"):
        if c in work.columns and str(work[c].dtype) == "category":
            work[c] = work[c].astype(int)
    return work.dropna(subset=num).reset_index(drop=True), num
