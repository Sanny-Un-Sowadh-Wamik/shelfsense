"""Precompute a slim serving frame so the API/dashboard stay light on free tiers.

Heavy work (feature build + model inference over the recent window) runs here, offline.
The API just reads the resulting parquet/JSON.

    uv run python scripts/build_serving.py
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from shelfsense.config import settings
from shelfsense.features.build import build_features
from shelfsense.models.anomaly import anomaly_scores

SERVING_COLS = ["date", "store_id", "item_id", "dept", "units",
                "forecast", "stockout_proba", "anomaly_score"]


def main(window_days: int = 120) -> None:
    art = settings.artifacts
    art.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(settings.data_processed / "panel.parquet")
    fdf, _ = build_features(panel)

    cutoff = pd.to_datetime(fdf["date"]).max() - pd.Timedelta(days=window_days)
    rec = fdf[fdf["date"] >= cutoff].copy().reset_index(drop=True)

    # forecast (categorical features ok for LightGBM)
    fc = joblib.load(art / "forecast_model.joblib")
    rec["forecast"] = np.clip(fc["model"].predict(rec[fc["feature_cols"]]), 0, None).round(2)

    # stockout (numeric: dow/month as int)
    so = joblib.load(art / "stockout_model.joblib")
    rec_num = rec.copy()
    for c in ("dow", "month"):
        rec_num[c] = rec_num[c].astype(int)
    rec["stockout_proba"] = so["model"].predict_proba(rec_num[so["features"]])[:, 1].round(4)

    # anomaly (current-observation signal)
    an = joblib.load(art / "anomaly_model.joblib")
    rec["units_ratio_7"] = rec["units"] / (rec["rmean_7"] + 1.0)
    rec["anomaly_score"] = anomaly_scores(an["model"], rec[an["features"]]).round(4)

    serving = rec[SERVING_COLS].copy()
    serving.to_parquet(art / "serving.parquet", index=False)

    # latest-date feature rows (for on-demand SHAP in the API/dashboard)
    latest_date = rec["date"].max()
    latest = rec[rec["date"] == latest_date].copy()
    keep = list(dict.fromkeys(["store_id", "item_id", "dept", "date", *fc["feature_cols"]]))
    latest[keep].to_parquet(art / "latest_features.parquet", index=False)

    # alerts on the latest date: top stockout risks + top anomalies
    def _top(col, kind):
        t = latest.nlargest(25, col)[["store_id", "item_id", "dept", col]].copy()
        return t.assign(type=kind, score=t[col].round(4))[["store_id", "item_id", "dept", "type", "score"]]

    alerts = pd.concat([_top("stockout_proba", "stockout"), _top("anomaly_score", "anomaly")],
                       ignore_index=True)
    alerts["date"] = latest_date
    alerts.to_parquet(art / "alerts.parquet", index=False)

    print(f"[serving] {len(serving):,} rows over {window_days}d → {latest_date.date()}")
    print(f"[serving] {len(alerts)} alerts; {len(latest)} latest-feature series saved")


if __name__ == "__main__":
    main()
