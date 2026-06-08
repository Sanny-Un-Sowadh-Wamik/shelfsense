"""Unsupervised anomaly detection with IsolationForest.

A demand-spike / spoilage / data-quality anomaly lives in the *current* observation,
so we score on present-day signals — most importantly ``units`` and its ratio to the
trailing 7-day mean (a value far from 1 is a spike or a collapse). The model is fit
without labels; the injected ``is_anomaly`` ground truth is used only to *grade* it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from ..features.build import build_features

ANOM_FEATURES = ["units", "units_ratio_7", "price", "on_promo", "temp_c", "precip_mm", "is_holiday"]


@dataclass
class AnomalyOutput:
    model: IsolationForest
    features: list[str]
    roc_auc: float
    pr_auc: float
    prevalence: float


def anomaly_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Current-observation feature frame for anomaly scoring (+ is_anomaly if present)."""
    fdf, _ = build_features(panel)
    fdf = fdf.copy()
    fdf["units_ratio_7"] = fdf["units"] / (fdf["rmean_7"] + 1.0)
    keep = ANOM_FEATURES + (["is_anomaly"] if "is_anomaly" in fdf.columns else [])
    return fdf[keep].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def train_anomaly(panel: pd.DataFrame, contamination: float = 0.01,
                  fit_sample: int = 200_000) -> AnomalyOutput:
    work = anomaly_frame(panel)
    X = work[ANOM_FEATURES]
    y = work["is_anomaly"].to_numpy() if "is_anomaly" in work.columns else np.zeros(len(work))

    fit_X = X.sample(min(fit_sample, len(X)), random_state=7) if len(X) > fit_sample else X
    iso = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=7, n_jobs=-1)
    iso.fit(fit_X)

    score = -iso.score_samples(X)  # invert so larger = more anomalous
    has_pos = y.sum() > 0
    return AnomalyOutput(
        model=iso,
        features=ANOM_FEATURES,
        roc_auc=round(roc_auc_score(y, score), 4) if has_pos else float("nan"),
        pr_auc=round(average_precision_score(y, score), 4) if has_pos else float("nan"),
        prevalence=round(float(y.mean()), 5),
    )


def anomaly_scores(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    return -model.score_samples(X)
