from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPLIT_MANIFEST_PATH = REPO_ROOT / "data" / "processed" / "split_manifest.json"
SCALER_PATH = REPO_ROOT / "data" / "processed" / "scaler_imi_vm20i.json"
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "features_imi_vm20i.parquet"


def assert_disjoint_run_splits(manifest: dict[str, Any]) -> None:
    """Assert zero run_id overlap across train/val/test splits."""
    splits = manifest.get("splits", manifest)
    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        entries = splits.get(split_name, [])
        for entry in entries:
            run_id = entry["run_id"] if isinstance(entry, dict) else str(entry)
            if run_id in seen and seen[run_id] != split_name:
                raise AssertionError(
                    f"Run-level leakage detected: run_id={run_id!r} "
                    f"appears in both {seen[run_id]!r} and {split_name!r}."
                )
            seen[run_id] = split_name


def test_split_manifest_has_no_run_leakage() -> None:
    """Validate real processed split_manifest.json when D1-DATA has generated it."""
    if not SPLIT_MANIFEST_PATH.exists():
        pytest.skip(f"D1-DATA gated: {SPLIT_MANIFEST_PATH} not yet generated.")

    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert_disjoint_run_splits(manifest)


def test_leakage_guard_passes_disjoint_runs() -> None:
    """Verify disjoint train/val/test run_ids pass leakage assertion."""
    manifest = {
        "splits": {
            "train": [{"run_id": "r01"}, {"run_id": "r02"}],
            "val": [{"run_id": "r03"}],
            "test": [{"run_id": "r04"}],
        }
    }
    assert_disjoint_run_splits(manifest)


def test_leakage_guard_catches_overlapping_runs() -> None:
    """Verify overlapping run_id across splits raises AssertionError."""
    leaky = {
        "splits": {
            "train": [{"run_id": "r01"}, {"run_id": "r02"}],
            "val": [{"run_id": "r02"}],
            "test": [{"run_id": "r03"}],
        }
    }
    with pytest.raises(AssertionError, match="Run-level leakage detected"):
        assert_disjoint_run_splits(leaky)


def test_scaler_split_bookkeeping_reconciliation(tmp_path: Path) -> None:
    """Reconcile assigned train runs vs non-empty windowed runs in TrainOnlyFeatureScaler."""
    from app.preprocessing.scaler import TrainOnlyFeatureScaler

    # Always-run synthetic reconciliation proving 1 sub-1s empty run accounts for N-1 fit_run_ids
    synth_df = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r2", "r2"],
            "split": ["train", "train", "train", "train"],
            "f0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assigned_train = {"r1", "r2", "r_empty_sub1s"}
    scaler = TrainOnlyFeatureScaler.fit(synth_df, ["f0"], allowed_split="train")
    assert assigned_train - set(scaler.fit_run_ids) == {"r_empty_sub1s"}
    assert scaler.fit_row_count == len(synth_df)

    # When local processed artifacts exist, verify exact dataset15 reconciliation
    if SPLIT_MANIFEST_PATH.exists() and SCALER_PATH.exists() and FEATURES_PATH.exists():
        manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        sc = TrainOnlyFeatureScaler.load(SCALER_PATH)
        feat_df = pd.read_parquet(FEATURES_PATH)
        train_feat = feat_df[feat_df["split"] == "train"]

        assigned_ids = {e["run_id"] for e in manifest["splits"]["train"]}
        observed_non_empty = {str(r) for r in train_feat["run_id"].unique()}
        empty_runs = assigned_ids - observed_non_empty

        assert len(assigned_ids) == 8
        assert len(sc.fit_run_ids) == 7
        assert set(sc.fit_run_ids) == observed_non_empty
        assert empty_runs == {"dataset15"}
        assert sc.fit_row_count == len(train_feat)


def test_baseline_cv_fits_scaler_strictly_inside_each_fold() -> None:
    """Verify scale-sensitive MLP fits StandardScaler only on fold train_runs, not val_runs."""
    from ml.baselines import _predict_probs_for_fold

    rng = np.random.default_rng(11)
    groups = {
        "vibration": ["v0", "v1"],
        "acoustic": ["a0"],
        "power": ["p0"],
        "context": ["c0"],
    }
    cols = ["v0", "v1", "a0", "p0", "c0"]

    tr_rows = []
    for rid, lbl, base in [("r_tr1", "normal", -1.0), ("r_tr2", "abnormal", 1.0)]:
        for _ in range(12):
            row = {"run_id": rid, "label": lbl}
            for c in cols:
                row[c] = float(base + rng.normal(0.0, 0.2))
            tr_rows.append(row)
    df_tr = pd.DataFrame(tr_rows)

    va_clean = pd.DataFrame(
        [{"run_id": "r_va_target", "label": "normal", **{c: -1.0 for c in cols}}]
    )
    va_with_outlier = pd.concat(
        [
            va_clean,
            pd.DataFrame(
                [
                    {
                        "run_id": "r_va_outer_train_outlier",
                        "label": "abnormal",
                        **{c: 1e6 for c in cols},
                    }
                    for _ in range(10)
                ]
            ),
        ],
        ignore_index=True,
    )

    p_clean = _predict_probs_for_fold(
        "B1_vibration", "mlp", df_tr, va_clean, groups, [], seed=42
    )
    p_with = _predict_probs_for_fold(
        "B1_vibration", "mlp", df_tr, va_with_outlier, groups, [], seed=42
    )
    # Predictions on row 0 must be identical regardless of extreme values in val_runs
    assert np.allclose(p_clean[0], p_with[0], atol=1e-7)
