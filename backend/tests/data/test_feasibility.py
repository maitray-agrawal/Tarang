"""Feasibility gate, streaming WAV audit, and feature-group schema checks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[3]
INSPECT_SCRIPT_PATH = REPO_ROOT / "scripts" / "data" / "inspect_msm.py"
DATASET_CARD_PATH = REPO_ROOT / "data" / "processed" / "dataset_card.json"
SPLITS_PATH = REPO_ROOT / "data" / "processed" / "splits.json"
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "features_imi_vm20i.parquet"
FEATURE_GROUPS_PATH = REPO_ROOT / "data" / "processed" / "feature_groups.json"


def _load_inspect_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("inspect_msm", INSPECT_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_streaming_wav_audit_detects_silence_and_clipping(tmp_path: Path) -> None:
    mod = _load_inspect_module()
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    wave = 0.1 * np.sin(2 * np.pi * 440.0 * t)
    # Inject a 0.2s digital silence run (9600 samples) and 120 clipped samples
    wave[10000:19600] = 0.0
    wave[30000:30120] = 1.0
    wav_path = tmp_path / "20240229_test_s0.wav"
    sf.write(wav_path, wave, sr, subtype="PCM_16")

    res = mod.inspect_wav_files([wav_path])
    audit = res["wav_audit"]
    assert audit["all_decoded_frames_match_header"] is True
    assert audit["total_decoded_frames"] == sr
    assert audit["max_nan_inf_count"] == 0
    assert audit["total_long_silence_runs"] == 1
    assert audit["max_clipping_ratio"] > 0.002


def test_data_derived_physical_modality_gate_excludes_mtconnect_and_motor_vib() -> None:
    mod = _load_inspect_module()
    xml_watt = {"electrical_items": [{"id": "watt", "type": "WATTAGE", "units": "WATT"}]}

    acc_valid = {
        "file_name": "r1_acc.csv",
        "columns": ["time", "acc0", "acc1"],
        "row_count": 51200,
        "nan_count": 0,
        "non_monotonic_steps": 0,
        "estimated_sample_rate_hz": 51200.0,
    }
    wav_valid = {
        "file_count": 3,
        "all_read_ok": True,
        "sample_rates_hz": [48000],
        "wav_audit": {"all_decoded_frames_match_header": True, "max_nan_inf_count": 0},
        "files": [
            {
                "file_name": f"r1_s{i}.wav",
                "nan_inf_count": 0,
                "sample_rate_hz": 48000,
                "decoded_frames": 48000,
            }
            for i in range(3)
        ],
    }
    mtc_with_watt_and_motor_vib = {
        "file_name": "r1_mtc.csv",
        "columns": ["time", "watt", "Spindle_Speed", "smarms", "xmapeak"],
        "row_count": 100,
        "non_monotonic_steps": 0,
        "estimated_sample_rate_hz": 6.85,
        "electrical": {"has_watt": True, "watt_valid": True, "watt_unit": "WATT"},
        "motor_vibration_columns": ["smarms", "xmapeak"],
    }

    phys_3 = mod.derive_run_physical_modalities(
        acc_valid, wav_valid, mtc_with_watt_and_motor_vib, None, xml_watt
    )
    assert phys_3["present_categories"] == ["acoustic", "electrical_power", "vibration"]
    assert phys_3["present_category_count"] == 3
    assert phys_3["categories"]["direct_electrical_current"]["present"] is False

    # Missing accelerometer must drop count to 2 (motor vib & MTConnect axes do NOT compensate)
    phys_2 = mod.derive_run_physical_modalities(
        None, wav_valid, mtc_with_watt_and_motor_vib, None, xml_watt
    )
    assert phys_2["present_categories"] == ["acoustic", "electrical_power"]
    assert phys_2["present_category_count"] == 2

    fake_machines = {
        "imi_vm20i": {
            "usable_downloaded_runs": [f"dataset{i}" for i in range(1, 9)],
            "usable_runs_label_counts": {"normal": 10, "abnormal": 10, "defective_tool": 10},
            "runs": [
                {
                    "run_id": f"dataset{i}",
                    "physical_modalities": phys_2,
                    "alignment": {
                        "recording_span_overlap_pct": 99.9,
                        "label_interval_coverage_pct": 100.0,
                        "actual_sample_coverage": {
                            "mtconnect": {"polling_max_gap_s": 0.2},
                        },
                    },
                }
                for i in range(1, 9)
            ],
        }
    }
    gate = mod.evaluate_feasibility_gate(fake_machines)
    assert gate["checks"]["physical_modalities_ge_3_derived"]["passed"] is False
    assert gate["checks"]["physical_modalities_ge_3_derived"]["observed_count"] == 2
    assert gate["verdict"] == "FAIL"


def test_real_dataset_card_feasibility_and_wav_audit_if_present() -> None:
    if not DATASET_CARD_PATH.exists():
        pytest.skip(f"Local raw data card not generated yet: {DATASET_CARD_PATH}")

    card = json.loads(DATASET_CARD_PATH.read_text(encoding="utf-8"))
    wav_audit = card["wav_audit"]
    assert wav_audit["total_wav_files"] == 36
    assert wav_audit["all_decoded_frames_match_header"] is True
    assert wav_audit["max_nan_inf_count"] == 0

    gate = card["feasibility_gate"]
    assert gate["recommended_config"] == "imi_vm20i"
    assert gate["verdict"] == "PASS"
    assert gate["checks"]["usable_runs_ge_8"]["passed"] is True
    assert gate["checks"]["all_3_classes_represented"]["passed"] is True

    phys_check = gate["checks"]["physical_modalities_ge_3_derived"]
    assert phys_check["passed"] is True
    assert phys_check["observed_count"] == 3
    assert phys_check["verified_common_categories"] == [
        "acoustic",
        "electrical_power",
        "vibration",
    ]
    assert phys_check["direct_electrical_current_present"] is False
    assert len(phys_check["per_run_evidence"]) == 12

    cov_check = gate["checks"]["time_coverage_ge_90pct"]
    assert cov_check["passed"] is True
    assert cov_check["min_acc_sample_completeness_pct"] >= 99.0
    assert gate["contract_caveat"]["imi_vm20i_current_amperes_present"] is False


def test_real_splits_parquet_and_feature_groups_if_present() -> None:
    if (
        not SPLITS_PATH.exists()
        or not FEATURES_PATH.exists()
        or not FEATURE_GROUPS_PATH.exists()
    ):
        pytest.skip("Local processed splits/features/feature_groups not generated yet.")

    from app.preprocessing.feature_groups import validate_feature_groups_doc

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    run_sets = {k: {e["run_id"] for e in v} for k, v in splits["splits"].items()}
    assert not (run_sets["train"] & run_sets["val"])
    assert not (run_sets["train"] & run_sets["test"])
    assert not (run_sets["val"] & run_sets["test"])

    dev_runs = run_sets["train"] | run_sets["val"]
    test_runs = run_sets["test"]
    assert splits["fold_pool"] == "outer_train_plus_val"
    assert set(splits["excluded_test_runs"]) == test_runs

    fold_val_union: set[str] = set()
    for fold in splits["group_k_folds"]:
        f_train = set(fold["train_runs"])
        f_val = set(fold["val_runs"])
        assert not (f_train & f_val)
        assert f_val.issubset(dev_runs)
        assert f_train == (dev_runs - f_val)
        assert not ((f_train | f_val) & test_runs)
        fold_val_union |= f_val
    assert fold_val_union == dev_runs

    df = pd.read_parquet(FEATURES_PATH)
    assert len(df) == 968
    assert {"run_id", "split", "label", "has_power", "power_unit"}.issubset(set(df.columns))
    assert bool(df["has_power"].all())
    assert (df["power_unit"] == "WATT").all()
    assert "has_current" not in df.columns
    assert set(df[df["split"] == "test"]["run_id"].unique()) == test_runs
    assert not (set(df[df["split"] == "test"]["run_id"].unique()) & fold_val_union)

    numeric_df = df.select_dtypes(include=[np.number])
    assert int(numeric_df.isna().sum().sum()) == 0
    assert bool(np.all(np.isfinite(numeric_df.to_numpy(dtype=np.float64))))
    assert {"normal", "abnormal", "defective_tool"} == set(df["label"].unique())

    fg = json.loads(FEATURE_GROUPS_PATH.read_text(encoding="utf-8"))
    validate_feature_groups_doc(list(df.columns), fg)
    assert not (set(fg["model_feature_columns"]) & set(fg["forbidden_columns"]))
    assert set(fg["mtconnect_leakage_audit"]["excluded_test_runs"]) == test_runs
    assert len(fg["power_linked_context_columns"]) >= 6

    scaler_path = FEATURES_PATH.parent / "scaler_imi_vm20i.json"
    if scaler_path.exists():
        from app.preprocessing.scaler import TrainOnlyFeatureScaler

        scaler = TrainOnlyFeatureScaler.load(scaler_path)
        assert set(scaler.fit_run_ids).issubset(run_sets["train"])
        assert not (set(scaler.fit_run_ids) & (run_sets["val"] | test_runs))
        assert set(scaler.feature_columns) == set(fg["model_feature_columns"])

    sig_path = FEATURES_PATH.parent / "signal_store_imi_vm20i.parquet"
    if sig_path.exists():
        sig_df = pd.read_parquet(sig_path)
        assert not (set(sig_df["run_id"].unique()) & test_runs)
        assert set(sig_df["split"].unique()).issubset({"train", "val"})
