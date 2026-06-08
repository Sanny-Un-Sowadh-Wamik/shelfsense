"""Rare-event stockout classifier.

Stockouts are ~2-4% of rows, so accuracy is meaningless — we optimise PR-AUC and
compare three honest takes on the imbalance: plain, class-weighted, and SMOTE
(applied **inside a pipeline so it only ever touches the training fold**, never the
held-out test set — the classic leakage trap with oversampling).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..config import settings
from ..features.build import build_features, numeric_matrix

LGB_CLF = {
    "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63,
    "n_jobs": -1, "verbosity": -1, "random_state": 7,
}


@dataclass
class StockoutOutput:
    summary: pd.DataFrame
    best_model: object
    best_name: str
    features: list[str]
    prevalence: float


def _time_holdout(work: pd.DataFrame, horizon: int, folds: int):
    days = np.sort(work["date"].unique())
    cut = days[len(days) - horizon * folds]
    return work[work["date"] < cut], work[work["date"] >= cut]


def train_stockout(panel: pd.DataFrame, horizon: int | None = None,
                   folds: int | None = None) -> StockoutOutput:
    horizon = horizon or settings.horizon
    folds = folds or settings.val_folds
    fdf, spec = build_features(panel)
    work, num = numeric_matrix(fdf, spec, keep=["stockout", "date"])

    tr, te = _time_holdout(work, horizon, folds)
    Xtr, ytr = tr[num], tr["stockout"].to_numpy()
    Xte, yte = te[num], te["stockout"].to_numpy()

    pos = int(ytr.sum())
    spw = (len(ytr) - pos) / max(pos, 1)
    configs = {
        "lgbm": lgb.LGBMClassifier(**LGB_CLF),
        "lgbm_classweight": lgb.LGBMClassifier(**LGB_CLF, scale_pos_weight=spw),
        "smote_lgbm": ImbPipeline([
            ("smote", SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=7)),
            ("clf", lgb.LGBMClassifier(**LGB_CLF)),
        ]),
    }

    rows, models = [], {}
    for name, clf in configs.items():
        clf.fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "model": name,
            "pr_auc": round(average_precision_score(yte, proba), 4),
            "roc_auc": round(roc_auc_score(yte, proba), 4),
            "precision": round(precision_score(yte, pred, zero_division=0), 4),
            "recall": round(recall_score(yte, pred, zero_division=0), 4),
            "f1": round(f1_score(yte, pred, zero_division=0), 4),
        })
        models[name] = clf

    summary = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best = summary.iloc[0]["model"]
    return StockoutOutput(summary, models[best], best, num, prevalence=round(float(yte.mean()), 4))
