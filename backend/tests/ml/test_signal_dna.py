"""Tests for Signal DNA health features, reliability curve, and natural-gap safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from ml.train_signal_dna import train_and_evaluate_signal_dna

from app.schemas import FailureType
from app.sensor_intelligence.signal_dna import (
    POWER_SIGNAL_DNA_FEATURE_NAMES,
    SIGNAL_DNA_FEATURE_NAMES,
    ModalityReferenceStats,
    SignalDNAHealthProvider,
    SignalDNAModel,
    extract_signal_dna_features,
)


def _synth_windows(n_runs_train: int = 4, n_runs_val: int = 2) -> tuple[dict, dict]:
    rng = np.random.default_rng(123)
    t_sig = np.linspace(0.0, 1.0, 512)
    run_windows: dict[str, list[dict]] = {}
    splits = {
        "splits": {"train": [], "val": [], "test": []},
        "group_k_folds": [],
    }

    all_rids = [f"tr_{i}" for i in range(n_runs_train)] + [f"va_{i}" for i in range(n_runs_val)]
    for rid in all_rids:
        sp = "train" if rid.startswith("tr_") else "val"
        splits["splits"][sp].append({"run_id": rid})
        mtc_df = pd.DataFrame(
            {
                "time": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 3.0]),
                "watt": np.array([1850.0, 1870.0, 1860.0, 1880.0, 1890.0, 1900.0]),
            }
        )
        wins = []
        for idx, (t0, t1, gap) in enumerate([(0.0, 1.0, False), (1.2, 2.2, True)]):
            vib = 25.0 * np.sin(2 * np.pi * 30 * t_sig) + rng.normal(0, 1.0, t_sig.size)
            aco = 0.25 * np.sin(2 * np.pi * 220 * t_sig) + rng.normal(0, 0.02, t_sig.size)
            pwr = (
                np.full(4, 1860.0)
                if gap
                else (1870.0 + 15.0 * np.sin(np.linspace(0, 3, 6)))
            )
            wins.append(
                {
                    "run_id": rid,
                    "window_id": f"{rid}_w{idx}",
                    "split": sp,
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "mtc_df": mtc_df,
                    "signals": {"vibration": vib, "acoustic": aco, "power": pwr},
                    "natural_mtc_gap": gap,
                }
            )
        run_windows[rid] = wins

    splits["group_k_folds"] = [
        {"fold": 0, "train_runs": all_rids[:4], "val_runs": all_rids[4:]},
        {"fold": 1, "train_runs": all_rids[2:], "val_runs": all_rids[:2]},
    ]
    return run_windows, splits


def test_signal_dna_train_eval_curve_and_natural_gap_protection(tmp_path: Path) -> None:
    run_windows, splits = _synth_windows()
    report_path = tmp_path / "signal_dna_report.json"
    model_path = tmp_path / "signal_dna.joblib"

    rep = train_and_evaluate_signal_dna(
        run_windows=run_windows,
        splits=splits,
        report_path=report_path,
        model_path=model_path,
        seed=42,
    )
    assert report_path.exists()
    assert model_path.exists()
    assert rep["natural_mtc_gap_check"]["natural_gap_windows_evaluated"] >= 2
    assert rep["natural_mtc_gap_check"]["confirmed_not_flagged"] is True
    assert "clopper_pearson_ci95" in rep["natural_mtc_gap_check"]
    assert rep["natural_mtc_gap_check"]["one_sided_95_upper_bound"] > 0.0
    assert rep["natural_mtc_gap_check"]["sample_size_warning"] is not None
    assert "false_alarm_rate" in rep["clean_window_false_alarm"]
    assert set(rep["clean_window_false_alarm"]["per_modality"]) == {
        "vibration",
        "acoustic",
        "power",
    }
    assert rep["reliability_calibration_summary"]["spearman_r_neg_severity"] > 0.3
    assert "overall_calibrated_ece" in rep["reliability_calibration_summary"]
    assert "operating_threshold" in rep["clean_window_false_alarm"]["per_modality"]["power"]
    assert "fault_recall_at_threshold" in rep["clean_window_false_alarm"]["per_modality"]["power"]
    assert rep["macro_f1"] > 0.6

    curve = rep["reliability_vs_severity"]
    assert curve[0]["mean_reliability"] > curve[-1]["mean_reliability"]
    assert curve[0]["ci95_low"] <= curve[0]["mean_reliability"] <= curve[0]["ci95_high"]
    assert "observed_healthy_rate" in curve[0] and "iqr_p75" in curve[0]

    loaded = SignalDNAModel.load(model_path)
    gap_pred = loaded.predict_one(
        "power",
        np.full(4, 1860.0),
        meta={"natural_mtc_gap": True, "is_injected_fault": False},
    )
    assert gap_pred["failure_type"] == FailureType.NONE.value
    assert gap_pred["natural_gap_protected"] is True

    hp = SignalDNAHealthProvider(loaded)
    statuses = hp.evaluate(
        signals={"vibration": run_windows["tr_0"][0]["signals"]["vibration"]}
    )
    assert len(statuses) == 4


def test_signal_dna_feature_signatures() -> None:
    t = np.linspace(0, 1, 256)
    clean = 10.0 * np.sin(2 * np.pi * 20 * t)
    ref = ModalityReferenceStats.fit_from_arrays([clean])
    f_clean = extract_signal_dna_features(clean, ref_stats=ref)
    f_flat = extract_signal_dna_features(np.full_like(clean, 5.0), ref_stats=ref)
    f_drift = extract_signal_dna_features(clean + np.linspace(0, 60, 256), ref_stats=ref)
    assert f_flat["diff_zero_ratio"] == 1.0
    assert f_flat["flatline_variance"] == 0.0
    assert f_drift["drift_slope_z"] > f_clean["drift_slope_z"] + 2.0

    # Power modality omits value-variance flatline/stale features and never clips on clean plateaus
    for bad_key in (
        "flatline_variance",
        "log_variance",
        "diff_zero_ratio",
        "max_stale_run_ratio",
        "unique_ratio",
    ):
        assert bad_key not in POWER_SIGNAL_DNA_FEATURE_NAMES
    expected_power = {
        "pwr_sample_count",
        "pwr_gap_ratio",
        "time_since_last_sample_s",
        "sample_jitter_s",
    }
    assert expected_power.issubset(POWER_SIGNAL_DNA_FEATURE_NAMES)
    assert len(SIGNAL_DNA_FEATURE_NAMES) == 12

    ref_pwr = ModalityReferenceStats.fit_from_arrays([np.array([4200.0, 4210.0, 4200.0])])
    f_pwr_plateau = extract_signal_dna_features(
        np.full(7, 4200.0),
        ref_stats=ref_pwr,
        meta={
            "t_start_s": 0.0,
            "t_end_s": 1.0,
            "sample_times": np.linspace(0.05, 0.90, 7),
        },
        modality="power",
    )
    assert f_pwr_plateau["clip_ratio"] == 0.0
    assert f_pwr_plateau["pwr_sample_count"] == 7.0
    assert f_pwr_plateau["pwr_gap_ratio"] == 0.0
    assert f_pwr_plateau["time_since_last_sample_s"] < 0.2


def test_signal_dna_batch_inference_and_fault_scoping(tmp_path: Path) -> None:
    """Verify predict_batch, fault-metadata scoping per modality, and latency tracking."""
    run_windows, splits = _synth_windows(n_runs_train=2, n_runs_val=1)
    model_path = tmp_path / "signal_dna.joblib"
    report_path = tmp_path / "signal_dna_report.json"
    train_and_evaluate_signal_dna(
        run_windows=run_windows,
        splits=splits,
        report_path=report_path,
        model_path=model_path,
        seed=42,
    )
    loaded = SignalDNAModel.load(model_path)
    hp = SignalDNAHealthProvider(loaded, model_path=model_path)

    sample = run_windows["tr_0"][0]["signals"]
    # Vibration dropout metadata must not leak injected_missing_ratio into acoustic/power
    statuses = hp.evaluate(
        window_meta={
            "has_vibration": False,
            "has_acoustic": True,
            "has_power": True,
            "has_mtconnect": True,
            "is_injected_fault": True,
            "injected_modality": "vibration",
            "injected_missing_ratio": 1.0,
        },
        signals={
            "vibration": np.zeros(32),
            "acoustic": sample["acoustic"],
            "power": sample["power"],
        },
    )
    by_mod = {s.modality.value: s for s in statuses}
    assert by_mod["vibration"].failure_type == FailureType.DROPOUT
    assert by_mod["acoustic"].failure_type != FailureType.DROPOUT
    assert hp.last_latency_ms > 0.0
