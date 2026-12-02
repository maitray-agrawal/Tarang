"""Unit tests for ml.diagnostics metrics, null-models, and candidate transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.diagnostics.core import (
    BINARY_LABELS,
    binarize_labels,
    classify_evidence_tier,
    cluster_bootstrap_macro_f1,
    compute_eta_squared,
    cramers_v,
    evaluate_b3_late_fusion,
    evaluate_observed_and_permutation_null,
    majority_baseline_oof,
    paired_comparison_against_ref,
    prepare_fold_arrays_for_method,
    robust_scale_by_run,
    stratified_random_baseline_oof,
    uniform_random_baseline_oof,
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
    assert "pooled_balanced_accuracy" in maj
    rand = stratified_random_baseline_oof(df, folds, n_draws=30, seed=42)
    unif = uniform_random_baseline_oof(df, folds, n_draws=30, seed=43)
    assert 0.1 <= rand["pooled_macro_f1_mean"] <= 0.6
    assert 0.1 <= unif["pooled_macro_f1_mean"] <= 0.6
    assert rand["ovr_auroc_chance"] == pytest.approx(0.5)
    assert len(rand["per_fold_expected"]) == 3
    assert len(rand["per_run_expected"]) == 6

    diag = evaluate_observed_and_permutation_null(
        "B1_vibration",
        df,
        folds,
        groups,
        [],
        n_permutations=19,
        seed=42,
        max_workers=1,
        n_boot=40,
    )
    assert diag["pooled_oof_macro_f1"] > 0.9
    assert diag["pooled_oof_balanced_accuracy"] > 0.9
    assert diag["pooled_oof_ovr_auroc"] > 0.95
    assert "balanced_accuracy" in diag["run_cluster_bootstrap"]
    assert "ovr_auroc" in diag["run_cluster_bootstrap"]
    assert "normal" in diag["run_cluster_bootstrap"]["per_class_recall"]
    assert diag["permutation_null"]["n_permutations"] == 19
    assert diag["permutation_null"]["p_value"] == pytest.approx(0.05, abs=1e-6)
    assert len(diag["confusion_matrix"]["matrix"]) == 3

    b3 = evaluate_b3_late_fusion(df, folds, groups, seed=42, n_boot=40)
    assert b3["pooled_oof_macro_f1"] > 0.9
    assert b3["pooled_oof_balanced_accuracy"] > 0.9
    assert b3["pooled_oof_ovr_auroc"] > 0.95

    paired = paired_comparison_against_ref(
        diag, rand["per_fold_expected"], rand["per_run_expected"], ref_name="stratified"
    )
    assert paired["by_fold"]["balanced_accuracy"]["n"] == 3
    assert paired["by_run"]["balanced_accuracy"]["n"] == 6
    assert paired["by_run"]["balanced_accuracy"]["wins"] == 6

    tier_info = classify_evidence_tier(diag, rand, unif)
    assert tier_info["macro_f1_tier"] == "tier_1_ci_excludes_nulls"
    assert tier_info["balanced_accuracy_tier"] == "tier_1_ci_excludes_nulls"

    # Synthetic Tier (ii) and Tier (iii) check
    tier2 = classify_evidence_tier(
        {
            "pooled_oof_macro_f1": 0.40,
            "pooled_oof_balanced_accuracy": 0.38,
            "run_cluster_bootstrap": {
                "macro_f1": {"ci95_low": 0.25, "ci95_high": 0.52},
                "balanced_accuracy": {"ci95_low": 0.28, "ci95_high": 0.48},
            },
        },
        {"pooled_macro_f1_mean": 0.27, "pooled_balanced_accuracy_mean": 0.33},
        {"pooled_macro_f1_mean": 0.33, "pooled_balanced_accuracy_mean": 0.333},
    )
    assert tier2["macro_f1_tier"] == "tier_2_point_only"
    assert tier2["balanced_accuracy_tier"] == "tier_2_point_only"

    tier3 = classify_evidence_tier(
        {
            "pooled_oof_macro_f1": 0.20,
            "pooled_oof_balanced_accuracy": 0.29,
            "run_cluster_bootstrap": {
                "macro_f1": {"ci95_low": 0.11, "ci95_high": 0.28},
                "balanced_accuracy": {"ci95_low": 0.22, "ci95_high": 0.35},
            },
        },
        {"pooled_macro_f1_mean": 0.27, "pooled_balanced_accuracy_mean": 0.33},
        {"pooled_macro_f1_mean": 0.33, "pooled_balanced_accuracy_mean": 0.333},
    )
    assert tier3["macro_f1_tier"] == "tier_3_does_not_beat_nulls"
    assert tier3["balanced_accuracy_tier"] == "tier_3_does_not_beat_nulls"

    boot = cluster_bootstrap_macro_f1(
        df["run_id"].tolist(), df["label"].tolist(), df["label"].tolist(), n_boot=30, seed=42
    )
    assert boot["mean"] == pytest.approx(1.0, abs=1e-6)

    scaled = robust_scale_by_run(df, ["vib_0"])
    r1_med = float(np.median(scaled[scaled["run_id"] == "r1"]["vib_0"]))
    assert r1_med == pytest.approx(0.0, abs=1e-6)

    binary = binarize_labels(df)
    assert set(binary["label"].unique()) == {"normal", "not_normal"}
    bin_diag = evaluate_observed_and_permutation_null(
        "B1_vibration",
        binary,
        folds,
        groups,
        [],
        labels=BINARY_LABELS,
        n_permutations=5,
        seed=42,
        max_workers=1,
        n_boot=30,
    )
    assert bin_diag["binary_chance"]["balanced_accuracy"] == pytest.approx(0.5)
    assert bin_diag["binary_chance"]["auroc"] == pytest.approx(0.5)
    assert bin_diag["prevalence"]["normal"]["count"] == 30
    assert bin_diag["prevalence"]["not_normal"]["count"] == 60


def test_ridge_residualizer_fit_strictly_inside_training_fold() -> None:
    """Poisoning validation cutting conditions/features must not change fold train fit."""
    rng = np.random.default_rng(19)
    groups = {
        "vibration": ["vib_0"],
        "acoustic": ["aco_0"],
        "power": ["pwr_0"],
        "context": ["ctx_spindle_rpm_mean", "ctx_feed_mm_s_mean"],
    }
    tr_rows = []
    for rid, lbl, rpm, base in [
        ("r_tr1", "normal", 3000.0, 0.0),
        ("r_tr2", "abnormal", 9000.0, 2.0),
    ]:
        for _ in range(15):
            r_val = rpm + float(rng.normal(0.0, 50.0))
            tr_rows.append(
                {
                    "run_id": rid,
                    "label": lbl,
                    "vib_0": float(0.001 * r_val + base + rng.normal(0.0, 0.1)),
                    "aco_0": float(0.002 * r_val + base),
                    "pwr_0": float(0.5 * r_val),
                    "ctx_spindle_rpm_mean": r_val,
                    "ctx_feed_mm_s_mean": float(20.0 + rng.normal(0.0, 1.0)),
                }
            )
    df_tr = pd.DataFrame(tr_rows)
    df_va_clean = pd.DataFrame(
        [
            {
                "run_id": "r_va_target",
                "label": "normal",
                "vib_0": 3.0,
                "aco_0": 6.0,
                "pwr_0": 1500.0,
                "ctx_spindle_rpm_mean": 3000.0,
                "ctx_feed_mm_s_mean": 20.0,
            }
        ]
    )
    df_va_poisoned = pd.concat(
        [
            df_va_clean,
            pd.DataFrame(
                [
                    {
                        "run_id": "r_va_poison",
                        "label": "abnormal",
                        "vib_0": 1e6,
                        "aco_0": 1e6,
                        "pwr_0": 1e6,
                        "ctx_spindle_rpm_mean": 1e6,
                        "ctx_feed_mm_s_mean": 1e6,
                    }
                    for _ in range(10)
                ]
            ),
        ],
        ignore_index=True,
    )
    fold = [
        {"fold": 0, "train_runs": ["r_tr1", "r_tr2"], "val_runs": ["r_va_target", "r_va_poison"]}
    ]

    arr_clean, _, _ = prepare_fold_arrays_for_method(
        "B2_early_fusion",
        pd.concat([df_tr, df_va_clean], ignore_index=True),
        fold,
        groups,
        [],
        residualize_ctx=True,
    )
    arr_poison, _, _ = prepare_fold_arrays_for_method(
        "B2_early_fusion",
        pd.concat([df_tr, df_va_poisoned], ignore_index=True),
        fold,
        groups,
        [],
        residualize_ctx=True,
    )
    X_tr_clean, _, X_va_clean, _ = arr_clean[0]
    X_tr_poison, _, X_va_poison, _ = arr_poison[0]
    assert np.allclose(X_tr_clean, X_tr_poison, atol=1e-12)
    assert np.allclose(X_va_clean[0], X_va_poison[0], atol=1e-12)
