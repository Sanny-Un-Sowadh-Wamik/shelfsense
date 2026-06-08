"""Train the forecasting ladder: walk-forward eval, MLflow tracking, save best model.

    uv run python scripts/train.py --quick            # fast smoke run (12 items, few trials)
    uv run python scripts/train.py                    # full run
    uv run python scripts/train.py --no-mlflow        # skip tracking
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from shelfsense.config import settings
from shelfsense.models.forecast import run_ladder


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the ShelfSense forecasting ladder.")
    ap.add_argument("--horizon", type=int, default=settings.horizon)
    ap.add_argument("--folds", type=int, default=settings.val_folds)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="sample 12 items + few trials")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    settings.ensure_dirs()
    panel = pd.read_parquet(settings.data_processed / "panel.parquet")
    if args.quick:
        keep = panel["item_id"].drop_duplicates().head(12)
        panel = panel[panel["item_id"].isin(keep)].copy()
        args.trials = min(args.trials, 5)

    out = run_ladder(panel, args.horizon, args.folds, args.trials, use_mlflow=not args.no_mlflow)

    art = settings.artifacts
    out.summary.to_csv(art / "forecast_summary.csv", index=False)
    joblib.dump(
        {"model": out.final_model, "feature_cols": out.spec.feature_cols,
         "cat_cols": out.spec.cat_cols, "final_name": out.final_name},
        art / "forecast_model.joblib",
    )
    (art / "forecast_metrics.json").write_text(
        json.dumps(
            {"winner": out.final_name, "horizon": args.horizon, "folds": args.folds,
             "rows": out.n_rows, "table": out.summary.to_dict(orient="records"),
             "best_params": out.best_params},
            indent=2, default=str,
        )
    )
    print(f"\n[train] winner = {out.final_name}  (rows={out.n_rows:,})")
    print(out.summary.to_string(index=False))


if __name__ == "__main__":
    main()
