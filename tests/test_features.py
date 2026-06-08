"""Feature engineering tests — the critical property is no target leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from shelfsense.features.build import build_features


def _toy_panel() -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    rows = []
    for item, scale in (("I1", 1), ("I2", 10)):
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt, "store_id": "S1", "item_id": item, "dept": "Beverages",
                    "price": 2.0, "on_promo": 0, "units": (i + 1) * scale,
                    "stockout": 0, "demand_true": (i + 1) * scale, "is_anomaly": 0,
                }
            )
    return pd.DataFrame(rows)


def test_row_count_and_columns_preserved():
    out, spec = build_features(_toy_panel())
    assert len(out) == 20
    assert spec.target == "units"
    for col in spec.feature_cols:
        assert col in out.columns


def test_lag_1_is_previous_value_and_first_is_nan():
    out, _ = build_features(_toy_panel())
    i1 = out[(out["store_id"] == "S1") & (out["item_id"] == "I1")].sort_values("date")
    assert np.isnan(i1["lag_1"].iloc[0])           # first day has no history
    assert i1["lag_1"].iloc[1] == 1                 # previous day's units
    assert i1["lag_1"].iloc[5] == 5


def test_rolling_mean_excludes_current_day():
    # I1 units = 1,2,3,...  shifted-by-1 rolling mean at the units=4 row is mean(1,2,3)=2,
    # which proves the current day's value (4) is NOT in the window.
    out, _ = build_features(_toy_panel())
    i1 = out[(out["store_id"] == "S1") & (out["item_id"] == "I1")].sort_values("date")
    row = i1[i1["units"] == 4].iloc[0]
    assert row["rmean_7"] == 2.0


def test_groups_do_not_bleed():
    # I2's first row must have NaN lag (no bleed from I1's tail).
    out, _ = build_features(_toy_panel())
    i2 = out[(out["store_id"] == "S1") & (out["item_id"] == "I2")].sort_values("date")
    assert np.isnan(i2["lag_1"].iloc[0])
    assert i2["lag_1"].iloc[1] == 10
