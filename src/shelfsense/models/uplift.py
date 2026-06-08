"""Promotion uplift — did the promo actually move units?

Regression-adjusted lift: OLS of ``log1p(units)`` on the promo flag plus calendar +
weather controls, isolating the promo effect from seasonality. We deliberately do NOT
control for price (the price cut is *part of* how a promo works), and we report the
naive ratio alongside to show why the adjustment matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..features.build import build_features

_FORMULA = "log_units ~ on_promo + C(dow) + C(month) + is_holiday + temp_z"


def _fit(df: pd.DataFrame) -> dict:
    model = smf.ols(_FORMULA, data=df).fit()
    coef = model.params["on_promo"]
    lo, hi = model.conf_int().loc["on_promo"]
    on = df.loc[df["on_promo"] == 1, "units"].mean()
    off = max(df.loc[df["on_promo"] == 0, "units"].mean(), 1e-9)
    return {
        "lift_pct": round((np.exp(coef) - 1) * 100, 1),
        "ci_low_pct": round((np.exp(lo) - 1) * 100, 1),
        "ci_high_pct": round((np.exp(hi) - 1) * 100, 1),
        "p_value": float(model.pvalues["on_promo"]),
        "naive_lift_pct": round((on / off - 1) * 100, 1),
        "n": int(model.nobs),
    }


def measure_uplift(panel: pd.DataFrame, by_item: bool = False) -> dict:
    fdf, _ = build_features(panel)
    df = fdf[["units", "on_promo", "dow", "month", "is_holiday", "temp_c", "item_id"]].copy()
    df["log_units"] = np.log1p(df["units"])
    df["dow"] = df["dow"].astype(int)
    df["month"] = df["month"].astype(int)
    df["temp_z"] = (df["temp_c"] - df["temp_c"].mean()) / (df["temp_c"].std() + 1e-9)

    result = {"overall": _fit(df)}
    if by_item:
        rows = []
        for item, g in df.groupby("item_id", observed=True):
            if g["on_promo"].nunique() < 2:
                continue
            try:
                rows.append({"item_id": str(item), **_fit(g)})
            except Exception:  # noqa: BLE001 — skip degenerate per-item fits
                continue
        result["by_item"] = pd.DataFrame(rows)
    return result
