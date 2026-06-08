"""SHAP reason-codes for ShelfSense's tree models.

``shap`` is imported lazily so importing this module (e.g. in the API) never fails
when SHAP isn't installed in a slim deploy image — it only matters when actually
explaining a prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _raw_model(model):
    """Unwrap an imbalanced-learn / sklearn pipeline to its final tree estimator."""
    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]
    return model


def _shap_values(explainer, X):
    vals = explainer.shap_values(X)
    if isinstance(vals, list):  # binary classifier → positive class
        vals = vals[1]
    return np.asarray(vals)


def explain_prediction(model, x_row: pd.DataFrame, top: int = 6) -> list[dict]:
    """Top contributing features for a single row, as signed SHAP reason-codes."""
    import shap

    raw = _raw_model(model)
    vals = _shap_values(shap.TreeExplainer(raw), x_row).reshape(len(x_row), -1)[0]
    order = np.argsort(np.abs(vals))[::-1][:top]
    return [
        {"feature": str(x_row.columns[i]),
         "shap": round(float(vals[i]), 4),
         "value": float(x_row.iloc[0, i])}
        for i in order
    ]


def global_importance(model, X: pd.DataFrame, sample: int = 5000, top: int = 15) -> pd.DataFrame:
    """Mean |SHAP| importance over a sample of rows."""
    import shap

    raw = _raw_model(model)
    Xs = X.sample(min(sample, len(X)), random_state=7) if len(X) > sample else X
    vals = _shap_values(shap.TreeExplainer(raw), Xs)
    imp = np.abs(vals).mean(axis=0)
    return (
        pd.DataFrame({"feature": list(X.columns), "importance": imp})
        .sort_values("importance", ascending=False)
        .head(top)
        .reset_index(drop=True)
    )
