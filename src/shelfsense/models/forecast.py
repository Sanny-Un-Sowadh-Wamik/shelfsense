"""Demand forecasting ladder: naive → seasonal-naive → LightGBM/XGBoost (Optuna).

Honest, leakage-free, walk-forward evaluated. The seasonal-naive baseline (last
week's sales) is the bar a model must clear — if a tuned GBT can't beat it, we say so.
A global gradient-boosted model is the M5-style workhorse here, not per-series ARIMA
(impractical across hundreds of series and rarely competitive on this kind of data).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ..config import settings
from ..features.build import FeatureSpec, build_features
from .evaluate import bias, mae, make_masks, rmse, summarize

DEFAULT_LGB = {
    "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_samples": 40, "random_state": 7, "n_jobs": -1, "verbosity": -1,
}
DEFAULT_XGB = {
    "n_estimators": 400, "learning_rate": 0.05, "max_depth": 8, "subsample": 0.8, "colsample_bytree": 0.8,
    "tree_method": "hist", "enable_categorical": True, "random_state": 7, "n_jobs": -1,
}


@dataclass
class LadderOutput:
    summary: pd.DataFrame
    results: list[dict]
    best_params: dict
    final_model: object
    final_name: str
    spec: FeatureSpec
    n_rows: int


def prepare_xy(frame: pd.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, np.ndarray]:
    return frame[spec.feature_cols], frame[spec.target].to_numpy()


def _predict(model, X) -> np.ndarray:
    return np.clip(model.predict(X), 0, None)


def _eval_baseline(fdf, spec, name, col, masks) -> list[dict]:
    out = []
    for i, (_, te) in enumerate(masks):
        sub = fdf.loc[te]
        y = sub[spec.target].to_numpy()
        p = np.clip(sub[col].fillna(0).to_numpy(), 0, None)
        out.append({"model": name, "fold": i, "rmse": rmse(y, p), "mae": mae(y, p), "bias": bias(y, p)})
    return out


def _eval_estimator(fdf, spec, name, make, masks) -> list[dict]:
    out = []
    for i, (tr, te) in enumerate(masks):
        Xtr, ytr = prepare_xy(fdf.loc[tr], spec)
        Xte, yte = prepare_xy(fdf.loc[te], spec)
        model = make()
        model.fit(Xtr, ytr)
        p = _predict(model, Xte)
        out.append({"model": name, "fold": i, "rmse": rmse(yte, p), "mae": mae(yte, p), "bias": bias(yte, p)})
    return out


def tune_lightgbm(fdf, spec, horizon, folds, n_trials) -> dict:
    """Optuna search on a validation window placed strictly before the test region."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    days = np.sort(fdf["date"].unique())
    test_start = len(days) - horizon * folds
    val_days = days[test_start - horizon : test_start]
    tr_days = days[: test_start - horizon]
    tr = fdf[fdf["date"].isin(tr_days)]
    va = fdf[fdf["date"].isin(val_days)]
    Xtr, ytr = prepare_xy(tr, spec)
    Xva, yva = prepare_xy(va, spec)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
        }
        model = lgb.LGBMRegressor(**{**DEFAULT_LGB, **params})
        model.fit(Xtr, ytr)
        return rmse(yva, _predict(model, Xva))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def _log_mlflow(out: LadderOutput, horizon: int, folds: int) -> None:
    try:
        import mlflow
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] skipped: {exc}")
        return
    mlflow.set_tracking_uri(f"sqlite:///{settings.root / 'mlflow.db'}")
    mlflow.set_experiment("shelfsense-forecast")
    for _, r in out.summary.iterrows():
        with mlflow.start_run(run_name=r["model"]):
            mlflow.log_params({"horizon": horizon, "folds": folds})
            mlflow.log_metrics({"rmse": float(r["rmse"]), "mae": float(r["mae"]),
                                "rel_mae_vs_snaive": float(r["rel_mae_vs_snaive"])})
            if r["model"] == "lightgbm_tuned" and out.best_params:
                mlflow.log_params(out.best_params)
    try:
        import mlflow.sklearn
        with mlflow.start_run(run_name=f"final_{out.final_name}"):
            mlflow.sklearn.log_model(out.final_model, name="model",
                                     registered_model_name="shelfsense-forecaster")
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] model registration skipped: {exc}")


def run_ladder(panel: pd.DataFrame, horizon: int | None = None, folds: int | None = None,
               trials: int = 20, use_mlflow: bool = True) -> LadderOutput:
    horizon = horizon or settings.horizon
    folds = folds or settings.val_folds
    fdf, spec = build_features(panel)
    masks = make_masks(fdf["date"], horizon, folds)

    results: list[dict] = []
    results += _eval_baseline(fdf, spec, "naive", "lag_1", masks)
    results += _eval_baseline(fdf, spec, "seasonal_naive", "lag_7", masks)
    results += _eval_estimator(fdf, spec, "lightgbm", lambda: lgb.LGBMRegressor(**DEFAULT_LGB), masks)
    results += _eval_estimator(fdf, spec, "xgboost", lambda: xgb.XGBRegressor(**DEFAULT_XGB), masks)

    best_params = tune_lightgbm(fdf, spec, horizon, folds, trials) if trials > 0 else {}
    if best_params:
        results += _eval_estimator(
            fdf, spec, "lightgbm_tuned",
            lambda: lgb.LGBMRegressor(**{**DEFAULT_LGB, **best_params}), masks,
        )

    summary = summarize(results)
    final_name = summary.iloc[0]["model"]
    final_model = _fit_final(fdf, spec, final_name, best_params)

    out = LadderOutput(summary, results, best_params, final_model, final_name, spec, len(fdf))
    if use_mlflow:
        _log_mlflow(out, horizon, folds)
    return out


def _fit_final(fdf, spec, name, best_params):
    """Refit the winning model on all rows for serving. Baselines fall back to LightGBM."""
    X, y = prepare_xy(fdf, spec)
    if name == "xgboost":
        model = xgb.XGBRegressor(**DEFAULT_XGB)
    elif name == "lightgbm_tuned":
        model = lgb.LGBMRegressor(**{**DEFAULT_LGB, **best_params})
    else:
        model = lgb.LGBMRegressor(**DEFAULT_LGB)
    model.fit(X, y)
    return model
