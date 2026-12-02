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


def test_qa_fold_residualized_preprocessor_isolation() -> None:
    """QA B2: FoldResidualizedPreprocessor fits Ridge & scalers on train rows only."""
    from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor

    rng = np.random.default_rng(19)
    groups = {
        "vibration": ["v0", "v1"],
        "acoustic": ["a0"],
        "power": ["p0"],
        "context": ["ctx_spindle_rpm_mean", "ctx_feed_mm_s_mean"],
    }
    tr_rows = []
    for rid, rpm in [("tr_a", 3000.0), ("tr_b", 9000.0)]:
        for _ in range(10):
            r = rpm + float(rng.normal(0.0, 25.0))
            tr_rows.append(
                {
                    "run_id": rid,
                    "label": "normal",
                    "v0": 0.002 * r + float(rng.normal(0, 0.05)),
                    "v1": -0.001 * r + float(rng.normal(0, 0.05)),
                    "a0": 0.003 * r,
                    "p0": 0.25 * r,
                    "ctx_spindle_rpm_mean": r,
                    "ctx_feed_mm_s_mean": 25.0,
                }
            )
    df_tr = pd.DataFrame(tr_rows)
    df_va_probe = df_tr.iloc[[0]].copy()
    df_va_probe["run_id"] = "va_probe"
    df_va_poison = pd.concat(
        [
            df_va_probe,
            pd.DataFrame(
                [
                    {
                        "run_id": "va_poison",
                        "label": "abnormal",
                        "v0": 1e7,
                        "v1": -1e7,
                        "a0": 1e7,
                        "p0": 1e7,
                        "ctx_spindle_rpm_mean": 1e7,
                        "ctx_feed_mm_s_mean": 1e7,
                    }
                    for _ in range(5)
                ]
            ),
        ],
        ignore_index=True,
    )

    prep = FoldResidualizedPreprocessor.fit(df_tr, groups, [])
    out_probe = prep.transform(df_va_probe)
    out_poison = prep.transform(df_va_poison)
    for mod in PHYSICAL_MODALITIES:
        assert np.allclose(out_probe[mod][0], out_poison[mod][0], atol=1e-7)
