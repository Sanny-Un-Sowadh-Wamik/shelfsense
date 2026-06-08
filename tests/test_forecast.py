"""Forecasting tests: split integrity, metrics, and a small end-to-end ladder run."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from shelfsense.config import Settings
from shelfsense.data.generate import generate
from shelfsense.models.evaluate import bias, mae, make_masks, rmse, time_splits
from shelfsense.models.forecast import run_ladder


def test_time_splits_are_ordered_and_disjoint():
    dates = pd.Series(pd.date_range("2022-01-01", periods=40, freq="D"))
    folds = list(time_splits(dates, horizon=5, folds=3))
    assert len(folds) == 3
    seen_test = []
    for train_days, test_days in folds:
        assert len(test_days) == 5
        assert max(train_days) < min(test_days)   # no peeking forward
        seen_test.append(set(pd.to_datetime(test_days)))
    assert seen_test[0].isdisjoint(seen_test[1])   # folds don't overlap


def test_make_masks_align_to_rows():
    dates = pd.Series(pd.date_range("2022-01-01", periods=30, freq="D"))
    masks = make_masks(dates, horizon=3, folds=2)
    tr, te = masks[0]
    assert tr.sum() > 0 and te.sum() == 3
    assert not (tr & te).any()                     # a row is never both train and test


def test_metrics_basic():
    y = np.array([1.0, 2.0, 3.0])
    assert rmse(y, y) == 0.0
    assert mae(y, np.array([2.0, 3.0, 4.0])) == 1.0
    assert bias(y, np.array([2.0, 3.0, 4.0])) == 1.0


def test_run_ladder_small_beats_baseline():
    cfg = Settings(n_stores=2, n_items=4, start=date(2022, 1, 1), end=date(2022, 4, 30))
    panel = generate(cfg).panel
    out = run_ladder(panel, horizon=3, folds=2, trials=0, use_mlflow=False)

    models = set(out.summary["model"])
    assert {"naive", "seasonal_naive", "lightgbm", "xgboost"}.issubset(models)
    assert out.final_model is not None
    # the gradient-boosted model should clear the seasonal-naive baseline on MAE
    by_model = out.summary.set_index("model")["mae"]
    assert by_model["lightgbm"] <= by_model["seasonal_naive"]
