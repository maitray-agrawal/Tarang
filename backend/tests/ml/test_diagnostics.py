"""Unit tests for ml.diagnostics metrics, null-models, and candidate transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.diagnostics.core import (
    binarize_labels,
    cluster_bootstrap_macro_f1,
    compute_eta_squared,
    cramers_v,
    evaluate_observed_and_permutation_null,
    majority_baseline_oof,
    robust_scale_by_run,
    stratified_random_baseline_oof,
)


def test_eta_squared_and_cramers_v_exact() -> None:
    # Pure between-group separation -> eta2 == 1.0
    vals = np.array([1.0, 1.0, 5.0, 5.0])
    grps = ["a", "a", "b", "b"]
    assert compute_eta_squared(vals, grps) == pytest.approx(1.0, abs=1e-6)
    # Identical group means -> eta2 == 0.0
    assert compute_eta_squared(
        np.array([1.0, 5.0, 1.0, 5.0]), ["a", "a", "b", "b"]
    ) == pytest.approx(0.0, abs=1e-6)
    assert cramers_v(
        ["r1", "r1", "r2", "r2"], ["normal", "normal", "abnormal", "abnormal"]
    ) == pytest.approx(1.0, abs=1e-6)


def test_chance_baselines_bootstrap_and_permutation_null() -> None:
    rng = np.random.default_rng(7)
    rows = []
    run_specs = [
        ("r1", "normal"),
        ("r2", "abnormal"),
        ("r3", "defective_tool"),
        ("r4", "normal"),
        ("r5", "abnormal"),
        ("r6", "defective_tool"),
    ]
    for rid, lbl in run_specs:
        shift = {"normal": 0.0, "abnormal": 4.0, "defective_tool": -4.0}[lbl]
        for _w in range(15):
            rows.append(
                {
                    "run_id": rid,
                    "label": lbl,
                    "vib_0": float(shift + rng.normal(0, 0.2)),
                    "aco_0": float(shift + rng.normal(0, 0.2)),
                    "pwr_0": float(shift + rng.normal(0, 0.2)),
                    "ctx_0": float(rng.normal(0, 1.0)),
                }
            )
    df = pd.DataFrame(rows)
    folds = [
        {"fold": 0, "train_runs": ["r1", "r2", "r3", "r4"], "val_runs": ["r5", "r6"]},
        {"fold": 1, "train_runs": ["r1", "r2", "r5", "r6"], "val_runs": ["r3", "r4"]},
        {"fold": 2, "train_runs": ["r3", "r4", "r5", "r6"], "val_runs": ["r1", "r2"]},
    ]
    groups = {
        "vibration": ["vib_0"],
        "acoustic": ["aco_0"],
        "power": ["pwr_0"],
        "context": ["ctx_0"],
    }

    maj = majority_baseline_oof(df, folds)
    assert maj["pooled_macro_f1"] < 0.4
    rand = stratified_random_baseline_oof(df, folds, n_draws=20, seed=42)
    assert 0.1 <= rand["pooled_macro_f1_mean"] <= 0.6

    diag = evaluate_observed_and_permutation_null(
        "B1_vibration",
        df,
        folds,
        groups,
        [],
        n_permutations=19,
        seed=42,
        max_workers=1,
    )
    assert diag["pooled_oof_macro_f1"] > 0.9
    assert diag["permutation_null"]["n_permutations"] == 19
    assert diag["permutation_null"]["p_value"] == pytest.approx(0.05, abs=1e-6)
    assert len(diag["confusion_matrix"]["matrix"]) == 3

    boot = cluster_bootstrap_macro_f1(
        df["run_id"].tolist(), df["label"].tolist(), df["label"].tolist(), n_boot=30, seed=42
    )
    assert boot["mean"] == pytest.approx(1.0, abs=1e-6)

    scaled = robust_scale_by_run(df, ["vib_0"])
    r1_med = float(np.median(scaled[scaled["run_id"] == "r1"]["vib_0"]))
    assert r1_med == pytest.approx(0.0, abs=1e-6)

    binary = binarize_labels(df)
    assert set(binary["label"].unique()) == {"normal", "not_normal"}
