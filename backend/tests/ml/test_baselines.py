"""Unit & leakage-safety tests for DEV-only baseline evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ml.baselines import load_dev_inputs, run_all_baselines


def test_baselines_dev_only_exclusion_and_determinism(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    data_dir = tmp_path / "processed"
    data_dir.mkdir(parents=True)

    vib_cols = [f"vib_f{i}" for i in range(4)]
    aco_cols = [f"aco_f{i}" for i in range(4)]
    pwr_cols = ["pwr_watt_mean", "pwr_watt_std"]
    ctx_cols = ["ctx_spindle_rpm_mean", "ctx_s_load_pct_mean"]
    model_cols = [*vib_cols, *aco_cols, *pwr_cols, *ctx_cols]

    # 6 DEV runs across all 3 classes + 1 held-out test run that MUST NEVER appear
    run_specs = [
        ("r1", "train", "normal"),
        ("r2", "train", "abnormal"),
        ("r3", "train", "defective_tool"),
        ("r4", "val", "normal"),
        ("r5", "val", "abnormal"),
        ("r6", "val", "defective_tool"),
        ("r_sealed_test", "test", "normal"),
    ]
    rows = []
    for rid, sp, lbl in run_specs:
        offset = {"normal": 0.0, "abnormal": 2.5, "defective_tool": -2.5}[lbl]
        for w in range(10):
            row = {
                "window_id": f"{rid}_w{w}",
                "run_id": rid,
                "split": sp,
                "label": lbl,
            }
            for c in model_cols:
                row[c] = float(offset + rng.normal(0.0, 0.3))
            rows.append(row)

    pd.DataFrame(rows).to_parquet(data_dir / "features_imi_vm20i.parquet", index=False)
    splits = {
        "fold_population_run_ids": ["r1", "r2", "r3", "r4", "r5", "r6"],
        "excluded_test_runs": ["r_sealed_test"],
        "splits": {
            "train": [{"run_id": "r1"}, {"run_id": "r2"}, {"run_id": "r3"}],
            "val": [{"run_id": "r4"}, {"run_id": "r5"}, {"run_id": "r6"}],
            "test": [{"run_id": "r_sealed_test"}],
        },
        "group_k_folds": [
            {"fold": 0, "train_runs": ["r1", "r2", "r3", "r4"], "val_runs": ["r5", "r6"]},
            {"fold": 1, "train_runs": ["r1", "r2", "r5", "r6"], "val_runs": ["r3", "r4"]},
            {"fold": 2, "train_runs": ["r3", "r4", "r5", "r6"], "val_runs": ["r1", "r2"]},
        ],
    }
    fg = {
        "groups": {
            "vibration": vib_cols,
            "acoustic": aco_cols,
            "power": pwr_cols,
            "context": ctx_cols,
            "meta": ["window_id", "run_id", "split", "label"],
        },
        "model_feature_columns": model_cols,
        "power_linked_context_columns": ["ctx_s_load_pct_mean"],
    }
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (data_dir / "feature_groups.json").write_text(json.dumps(fg), encoding="utf-8")

    dev_df, _, _ = load_dev_inputs(data_dir)
    assert "r_sealed_test" not in set(dev_df["run_id"].unique())
    assert set(dev_df["split"].unique()) == {"train", "val"}

    out1 = run_all_baselines(
        data_dir=data_dir,
        output_dir=tmp_path / "out1",
        seeds=(42, 43),
        n_permutations=2,
        n_bootstrap=20,
        max_workers=1,
    )
    assert all(
        "method_config_hash" in r and len(r["method_config_hash"]) == 16
        for r in out1["results"]
    )
    for row in out1["results"]:
        assert "across_folds" in row
        assert row["across_folds"]["macro_f1_fixed_3class"]["std"] >= 0.0
        assert "run_cluster_bootstrap" in row
        assert (
            row["run_cluster_bootstrap"]["ci95_low"]
            <= row["run_cluster_bootstrap"]["ci95_high"]
        )
        assert row["permutation_null"]["n_permutations"] == 2
        assert 0.0 < float(row["permutation_null"]["p_value"]) <= 1.0

    # Reproducibility + per-method hash invariance across full suite vs filtered run
    out2 = run_all_baselines(
        data_dir=data_dir,
        output_dir=tmp_path / "out2",
        methods=("B2_early_fusion",),
        families=("hgb", "mlp"),
        seeds=(42, 43),
        n_permutations=2,
        n_bootstrap=20,
        max_workers=1,
    )
    assert len(out1["results"]) == 12  # 6 methods x 2 families
    assert (tmp_path / "out1" / "dev_baselines_summary.json").exists()
    assert (tmp_path / "out1" / "dev_baselines_table.csv").exists()

    for fam in ("hgb", "mlp"):
        suite_match = next(
            r for r in out1["results"] if r["method"] == "B2_early_fusion" and r["family"] == fam
        )
        solo_match = next(r for r in out2["results"] if r["family"] == fam)
        assert solo_match["method_config_hash"] == suite_match["method_config_hash"]
        assert (
            solo_match["overall_oof"]["macro_f1"]["mean"]
            == suite_match["overall_oof"]["macro_f1"]["mean"]
        )
        assert 0.0 <= suite_match["overall_oof"]["macro_f1"]["mean"] <= 1.0
