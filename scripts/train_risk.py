"""Train stockout + anomaly detectors, save artifacts, log to MLflow.

    uv run python scripts/train_risk.py --quick
    uv run python scripts/train_risk.py
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from shelfsense.config import settings
from shelfsense.models.anomaly import train_anomaly
from shelfsense.models.stockout import train_stockout


def _log_mlflow(so, an) -> None:
    try:
        import mlflow
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] skipped: {exc}")
        return
    mlflow.set_tracking_uri(f"sqlite:///{settings.root / 'mlflow.db'}")
    mlflow.set_experiment("shelfsense-risk")
    best = so.summary.iloc[0]
    with mlflow.start_run(run_name=f"stockout_{so.best_name}"):
        mlflow.log_metrics({k: float(best[k]) for k in ["pr_auc", "roc_auc", "precision", "recall", "f1"]})
    if an.roc_auc == an.roc_auc:  # not NaN
        with mlflow.start_run(run_name="anomaly_isoforest"):
            mlflow.log_metrics({"roc_auc": float(an.roc_auc), "pr_auc": float(an.pr_auc)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ShelfSense risk detectors.")
    ap.add_argument("--quick", action="store_true", help="sample 12 items")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    settings.ensure_dirs()
    panel = pd.read_parquet(settings.data_processed / "panel.parquet")
    if args.quick:
        keep = panel["item_id"].drop_duplicates().head(12)
        panel = panel[panel["item_id"].isin(keep)].copy()

    so = train_stockout(panel)
    an = train_anomaly(panel)

    art = settings.artifacts
    joblib.dump({"model": so.best_model, "features": so.features, "name": so.best_name},
                art / "stockout_model.joblib")
    joblib.dump({"model": an.model, "features": an.features}, art / "anomaly_model.joblib")
    so.summary.to_csv(art / "stockout_summary.csv", index=False)
    (art / "risk_metrics.json").write_text(
        json.dumps(
            {"stockout": {"winner": so.best_name, "prevalence": so.prevalence,
                          "table": so.summary.to_dict(orient="records")},
             "anomaly": {"roc_auc": an.roc_auc, "pr_auc": an.pr_auc, "prevalence": an.prevalence}},
            indent=2, default=str,
        )
    )
    if not args.no_mlflow:
        _log_mlflow(so, an)

    print(f"[stockout] winner={so.best_name}  test prevalence={so.prevalence}")
    print(so.summary.to_string(index=False))
    print(f"[anomaly]  IsolationForest  roc_auc={an.roc_auc}  pr_auc={an.pr_auc}  prevalence={an.prevalence}")


if __name__ == "__main__":
    main()
