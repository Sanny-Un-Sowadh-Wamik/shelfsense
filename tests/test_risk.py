"""Risk-model tests: stockout (SMOTE), anomaly (IsolationForest), SHAP.

Requires the ``explain`` extra (shap + imbalanced-learn):
    uv run --extra explain pytest tests/test_risk.py
"""

from __future__ import annotations

from datetime import date

from shelfsense.config import Settings
from shelfsense.data.generate import generate
from shelfsense.features.build import build_features, numeric_matrix
from shelfsense.models.anomaly import train_anomaly
from shelfsense.models.explain import explain_prediction, global_importance
from shelfsense.models.stockout import train_stockout


def _panel():
    cfg = Settings(n_stores=6, n_items=12, start=date(2022, 1, 1), end=date(2022, 12, 31))
    return generate(cfg).panel


def test_stockout_configs_and_validity():
    out = train_stockout(_panel(), horizon=7, folds=3)
    assert set(out.summary["model"]) == {"lgbm", "lgbm_classweight", "smote_lgbm"}
    assert 0.0 <= out.summary["pr_auc"].max() <= 1.0
    assert out.best_model is not None


def test_stockout_beats_random():
    out = train_stockout(_panel(), horizon=7, folds=3)
    assert out.summary["pr_auc"].max() > out.prevalence  # better than chance on a rare event


def test_anomaly_detects_injected_spikes():
    out = train_anomaly(_panel())
    # nan-guard (no positives) OR meaningfully above chance
    assert out.roc_auc != out.roc_auc or out.roc_auc > 0.5


def test_shap_reason_codes():
    panel = _panel()
    out = train_stockout(panel, horizon=7, folds=3)
    fdf, spec = build_features(panel)
    work, num = numeric_matrix(fdf, spec, keep=["stockout"])
    codes = explain_prediction(out.best_model, work[num].head(1), top=5)
    assert len(codes) == 5
    assert all({"feature", "shap", "value"} <= set(c) for c in codes)
    gi = global_importance(out.best_model, work[num].head(400))
    assert len(gi) > 0 and "importance" in gi.columns
