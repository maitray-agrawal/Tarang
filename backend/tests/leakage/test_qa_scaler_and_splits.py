"""QA leakage verification: disjoint splits, group folds, and strict train-only scaler fit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.preprocessing.scaler import TrainOnlyFeatureScaler
from tests.leakage.test_split_leakage import assert_disjoint_run_splits


def test_qa_scaler_train_only_invariance_under_extreme_val_test() -> None:
    """Verify scaler refuses val/test and produces identical parameters regardless of val/test."""
    train_df = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r2", "r2"],
            "split": ["train", "train", "train", "train"],
            "x1": [10.0, 20.0, 30.0, 40.0],
            "x2": [1.0, 2.0, 3.0, 4.0],
        }
    )
    val_df = pd.DataFrame({"run_id": ["r3"], "split": ["val"], "x1": [1e9], "x2": [-1e9]})
    test_df = pd.DataFrame({"run_id": ["r4"], "split": ["test"], "x1": [1e12], "x2": [1e12]})

    with pytest.raises(ValueError, match="Leakage guard triggered"):
        TrainOnlyFeatureScaler.fit(pd.concat([train_df, val_df]), ["x1", "x2"])
    with pytest.raises(ValueError, match="Leakage guard triggered"):
        TrainOnlyFeatureScaler.fit(pd.concat([train_df, test_df]), ["x1", "x2"])

    scaler = TrainOnlyFeatureScaler.fit(train_df, ["x1", "x2"])
    assert scaler.fit_run_ids == ["r1", "r2"]
    assert scaler.means["x1"] == pytest.approx(25.0)
    assert scaler.stds["x1"] == pytest.approx(float(np.std([10.0, 20.0, 30.0, 40.0])))

    with pytest.raises(AssertionError):
        assert_disjoint_run_splits(
            {"splits": {"train": ["r1"], "val": ["r2"], "test": ["r1"]}}
        )
