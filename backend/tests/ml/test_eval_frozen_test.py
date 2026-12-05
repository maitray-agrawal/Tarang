"""Unit tests for `ml.eval_frozen_test` (--dry-run-dev schema, seeds, hashes, and split safety)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ml import eval_frozen_test
from ml.tarang_trainer import TarangTrainConfig

from app.schemas import ExperimentResult


def _write_synthetic_holdout_workspace(
    tmp_path: Path, *, include_leaked_test_in_dev: bool = False
) -> Path:
    repo = tmp_path / "repo"
    data_dir = repo / "data" / "processed"
    raw_root = repo / "data" / "raw" / "msm"
    res_dir = repo / "ml" / "results"
    cache_dir = repo / "artifacts" / "cache" / "fault_injector"
    data_dir.mkdir(parents=True)
    raw_root.mkdir(parents=True)
    res_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    # Minimal physical + context columns
    vib_cols = [f"v_{i}" for i in range(4)]
    aco_cols = [f"a_{i}" for i in range(4)]
    pwr_cols = [f"p_{i}" for i in range(4)]
    ctx_cols = ["spindle_rpm", "feed_mm_min"]
    groups = {
        "vibration": vib_cols,
        "acoustic": aco_cols,
        "power": pwr_cols,
        "context": ctx_cols,
    }
    fg = {"groups": groups, "power_linked_context_columns": ["p_0"]}
    (data_dir / "feature_groups.json").write_text(json.dumps(fg), encoding="utf-8")

    splits = {
        "fold_population_run_ids": ["dataset1", "dataset2", "dataset16", "dataset3"],
        "excluded_test_runs": ["dataset4", "dataset5"],
    }
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    rng = np.random.default_rng(7)
    rows: list[dict[str, Any]] = []
    noise_rows: list[dict[str, Any]] = []
    labels = ["normal", "abnormal", "defective_tool"]

    run_specs = [
        ("dataset1", "train", 18),
        ("dataset2", "train", 18),
        ("dataset16", "val", 12),
        ("dataset3", "val", 12),
        ("dataset4", "test", 9),
        ("dataset5", "test", 9),
    ]
    if include_leaked_test_in_dev:
        run_specs.append(("dataset4", "train", 6))

    for rid, split_name, n_win in run_specs:
        for i in range(n_win):
            wid = f"{rid}_w{i}"
            lbl = labels[(i + (1 if rid == "dataset3" else 0)) % 3]
            rec: dict[str, Any] = {
                "window_id": wid,
                "run_id": rid,
                "split": split_name,
                "label": lbl,
                "t_start_s": float(i),
                "t_end_s": float(i + 0.5),
                "pwr_sample_count": 5.0,
                "pwr_watt_mean": 100.0,
            }
            nrec: dict[str, Any] = {
                "window_id": wid,
                "run_id": rid,
                "s_vib_clean": 0.92,
                "s_aco_clean": 0.94,
                "s_pwr_clean": 0.90,
                "s_vib_noise": 0.08,
                "s_aco_noise": 0.05,
                "s_pwr_noise": 0.12,
            }
            for col in [*vib_cols, *aco_cols, *pwr_cols, *ctx_cols]:
                val = float(rng.normal())
                rec[col] = val
                if not col.startswith(("spindle_", "feed_")):
                    nrec[f"noise__{col}"] = val + float(rng.normal(scale=0.5))
            rows.append(rec)
            if split_name != "test":
                noise_rows.append(nrec)

    pd.DataFrame(rows).to_parquet(data_dir / "features_imi_vm20i.parquet", index=False)
    pd.DataFrame(noise_rows).to_parquet(cache_dir / "dev_e3_and_aug.parquet", index=False)

    # Search summary & trust calibration matching Trial 13 config hash 681844e57e2bbae0
    win_cfg = TarangTrainConfig(dropout_p=0.35, emb_dim=32, weight_decay=0.0001, lr=0.0003)
    cfg_hash = win_cfg.config_hash()
    assert cfg_hash == "681844e57e2bbae0"

    (res_dir / "search_summary.json").write_text(
        json.dumps(
            {
                "winning_config_hash": cfg_hash,
                "winning_trial": {
                    "trial_id": 13,
                    "dropout_p": 0.35,
                    "emb_dim": 32,
                    "weight_decay": 0.0001,
                    "lr": 0.0003,
                },
            }
        ),
        encoding="utf-8",
    )
    (res_dir / "trust_calibration_dev.json").write_text(
        json.dumps(
            {
                "winning_config_hash": cfg_hash,
                "deploy_temperature": 9.999995,
                "abstention_policy": {
                    "mode": "sensor_health_only",
                    "thresholds": {"sensor_health_min": 0.55},
                },
            }
        ),
        encoding="utf-8",
    )
    return repo


def test_dry_run_dev_refuses_dataset4_and_dataset5(tmp_path: Path) -> None:
    """--dry-run-dev must reject dataset4/dataset5 in requests and leaky DEV splits."""
    stub_sdna = tmp_path / "missing_sdna.joblib"
    with pytest.raises(ValueError, match="sealed test runs"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=True,
            eval_runs=("dataset4", "dataset5"),
            signal_dna_path=stub_sdna,
        )
    with pytest.raises(ValueError, match="sealed test runs"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=True,
            eval_runs=("dataset16", "dataset4"),
            signal_dna_path=stub_sdna,
        )

    leaky_repo = _write_synthetic_holdout_workspace(tmp_path, include_leaked_test_in_dev=True)
    with pytest.raises(ValueError, match="sealed test runs"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=True,
            repo_root=eval_frozen_test.REPO_ROOT,
            data_dir=leaky_repo / "data" / "processed",
            raw_root=leaky_repo / "data" / "raw" / "msm",
            search_summary_path=leaky_repo / "ml" / "results" / "search_summary.json",
            trust_json_path=leaky_repo / "ml" / "results" / "trust_calibration_dev.json",
            signal_dna_path=stub_sdna,
            train_noise_cache_path=leaky_repo
            / "artifacts"
            / "cache"
            / "fault_injector"
            / "dev_e3_and_aug.parquet",
            out_dir=tmp_path / "out_leaky",
        )


def test_eval_frozen_test_checks_config_and_freeze_hashes(tmp_path: Path) -> None:
    """Wrong freeze-hash or mismatched config-hash must fail loudly before evaluation."""
    repo = _write_synthetic_holdout_workspace(tmp_path)
    stub_sdna = tmp_path / "missing_sdna.joblib"

    with pytest.raises(ValueError, match="Canonical freeze hash mismatch"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=True,
            freeze_hash="0" * 64,
            data_dir=repo / "data" / "processed",
            raw_root=repo / "data" / "raw" / "msm",
            search_summary_path=repo / "ml" / "results" / "search_summary.json",
            trust_json_path=repo / "ml" / "results" / "trust_calibration_dev.json",
            signal_dna_path=stub_sdna,
            train_noise_cache_path=repo
            / "artifacts"
            / "cache"
            / "fault_injector"
            / "dev_e3_and_aug.parquet",
            out_dir=tmp_path / "out_bad_freeze",
        )

    with pytest.raises(ValueError, match="requires a valid --freeze-hash"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=False,
            freeze_hash=None,
            data_dir=repo / "data" / "processed",
            signal_dna_path=stub_sdna,
        )

    with pytest.raises(ValueError, match="Expected config_hash"):
        eval_frozen_test.run_holdout_evaluation(
            dry_run_dev=True,
            expected_config_hash="deadbeefdeadbeef",
            data_dir=repo / "data" / "processed",
            raw_root=repo / "data" / "raw" / "msm",
            search_summary_path=repo / "ml" / "results" / "search_summary.json",
            trust_json_path=repo / "ml" / "results" / "trust_calibration_dev.json",
            signal_dna_path=stub_sdna,
            train_noise_cache_path=repo
            / "artifacts"
            / "cache"
            / "fault_injector"
            / "dev_e3_and_aug.parquet",
            out_dir=tmp_path / "out_bad_cfg",
        )


def test_dry_run_dev_writes_valid_5seed_schema_to_temp_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --dry-run-dev writes 5-seed E1..E5 schema to temp dir without reading test rows."""
    repo = _write_synthetic_holdout_workspace(tmp_path)
    noise_lookup = pd.read_parquet(
        repo / "artifacts" / "cache" / "fault_injector" / "dev_e3_and_aug.parquet"
    )

    read_calls: list[dict[str, Any]] = []
    real_read_parquet = pd.read_parquet

    def _spy_read_parquet(path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        read_calls.append({"path": str(path), "filters": kwargs.get("filters")})
        return real_read_parquet(path, *args, **kwargs)

    def _stub_eval_corruptions(df_target: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        eval_frozen_test.assert_no_sealed_runs(
            df_target["run_id"].astype(str).tolist(), context="stub_eval_corruptions"
        )
        return noise_lookup[noise_lookup["run_id"].isin(df_target["run_id"])].reset_index(drop=True)

    monkeypatch.setattr(eval_frozen_test.pd, "read_parquet", _spy_read_parquet)
    monkeypatch.setattr(
        eval_frozen_test, "build_corruptions_for_dataframe", _stub_eval_corruptions
    )

    # Verify tempfile output works cleanly and matches current freeze hash when supplied
    current_freeze = eval_frozen_test.compute_freeze_hash(eval_frozen_test.REPO_ROOT)
    out_root = tmp_path / "temp_dry_run"
    monkeypatch.setattr(
        eval_frozen_test.tempfile,
        "mkdtemp",
        lambda prefix="": str((out_root.mkdir(parents=True, exist_ok=True) or out_root)),
    )

    stub_sdna = tmp_path / "missing_sdna.joblib"

    summary = eval_frozen_test.run_holdout_evaluation(
        dry_run_dev=True,
        freeze_hash=current_freeze,
        expected_config_hash="681844e57e2bbae0",
        seeds=(42, 43, 44, 45, 46),
        data_dir=repo / "data" / "processed",
        raw_root=repo / "data" / "raw" / "msm",
        search_summary_path=repo / "ml" / "results" / "search_summary.json",
        trust_json_path=repo / "ml" / "results" / "trust_calibration_dev.json",
        signal_dna_path=stub_sdna,
        train_noise_cache_path=repo
        / "artifacts"
        / "cache"
        / "fault_injector"
        / "dev_e3_and_aug.parquet",
        out_dir=None,
    )

    # Verify parquet read filtered strictly to train/val (dataset4/5 rows never loaded)
    feat_reads = [c for c in read_calls if "features_imi_vm20i.parquet" in c["path"]]
    assert feat_reads and feat_reads[0]["filters"] == [("split", "in", ["train", "val"])]

    assert summary["dry_run_dev"] is True
    assert summary["eval_runs"] == ["dataset16", "dataset3"]
    assert summary["seeds"] == [42, 43, 44, 45, 46]
    assert summary["config_hash"] == "681844e57e2bbae0"
    assert summary["freeze_hash_verified"] == current_freeze
    assert Path(summary["out_dir"]) == out_root

    for sc in ("E1", "E2", "E3", "E4", "E5"):
        ep = out_root / f"{sc}.json"
        assert ep.exists()
        parsed = ExperimentResult.model_validate_json(ep.read_text(encoding="utf-8"))
        assert parsed.id == sc
        assert parsed.seeds == 5
        assert parsed.config_hash == "681844e57e2bbae0"
        assert "dry-run dev" in parsed.name.lower()
        methods = {r.method for r in parsed.rows}
        expected_methods = {
            "B1_acoustic",
            "B4_mask_aware",
            "TARANG",
            "UniformRandomNull",
            "StratifiedRandomNull",
        }
        assert expected_methods.issubset(methods)

    eval_sum = json.loads((out_root / "eval_summary.json").read_text(encoding="utf-8"))
    assert set(eval_sum["loro_by_run"]["E1"].keys()) == {"dataset16", "dataset3"}
    assert "TARANG" in eval_sum["bootstrap_ci_95"]["E1"]
    assert "wide confidence intervals" in eval_sum["interval_disclosure"].lower()
