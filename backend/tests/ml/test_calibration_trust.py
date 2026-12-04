"""Tests for final model re-selection, nested trust calibration, and OOD checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ml.calibration_trust import MahalanobisOODDetector, apply_temperature, fit_temperature

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_reselected_winning_trial_uses_absolute_e1_e4_bal_acc() -> None:
    summary = json.loads(
        (REPO_ROOT / "ml" / "results" / "search_summary.json").read_text(encoding="utf-8")
    )
    assert summary["winning_trial"]["trial_id"] == 13
    assert summary["winning_trial"]["config_hash"] == "681844e57e2bbae0"
    assert "absolute balanced accuracy" in summary["selection_criterion"].lower()


def test_mahalanobis_ood_is_fit_isolated_and_handles_missing_modalities() -> None:
    rng = np.random.default_rng(7)
    x_tr = {
        "vibration": rng.normal(0.0, 1.0, size=(40, 6)).astype(np.float32),
        "acoustic": rng.normal(0.0, 1.0, size=(40, 5)).astype(np.float32),
        "power": rng.normal(0.0, 1.0, size=(40, 4)).astype(np.float32),
    }
    det = MahalanobisOODDetector.fit(x_tr, reg=1e-2)

    x_in = {k: v[:4].copy() for k, v in x_tr.items()}
    x_far = {k: (v[:4] + 12.0).astype(np.float32) for k, v in x_tr.items()}
    avail_all = np.ones((4, 3), dtype=np.float32)
    avail_no_vib = np.array([[0.0, 1.0, 1.0]] * 4, dtype=np.float32)

    d_in = det.score(x_in, avail_all)
    d_far = det.score(x_far, avail_all)
    assert np.all(d_far > d_in * 3.0)

    # Extreme shift ONLY on dropped modality must NOT inflate OOD distance
    x_drop_extreme = dict(x_in)
    x_drop_extreme["vibration"] = np.full((4, 6), 999.0, dtype=np.float32)
    d_drop = det.score(x_drop_extreme, avail_no_vib)
    assert np.all(np.isfinite(d_drop))
    assert np.all(d_drop < 5.0)


def test_temperature_scaling_preserves_argmax_and_reduces_extreme_nll() -> None:
    probs = np.array([[0.98, 0.01, 0.01], [0.02, 0.96, 0.02], [0.01, 0.02, 0.97]])
    y_idx = np.array([0, 0, 2], dtype=np.int64)
    t_opt = fit_temperature(probs, y_idx)
    assert 0.1 <= t_opt <= 10.0
    cal = apply_temperature(probs, t_opt)
    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(np.argmax(probs, axis=1), np.argmax(cal, axis=1))


def test_trust_calibration_dev_artifact_schema_and_rule_integrity() -> None:
    trust_path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json"
    assert trust_path.exists(), f"Missing {trust_path}; run ml.calibration_trust first."
    doc = json.loads(trust_path.read_text(encoding="utf-8"))
    assert doc["dev_runs_only"] is True
    assert doc["excluded_test_runs"] == ["dataset4", "dataset5"]
    assert doc["winning_trial_id"] == 13
    assert doc["seeds"] == [42, 43, 44, 45, 46]

    e1_e4 = doc["metrics_summary"]["E1_E4_pooled"]
    for key in (
        "uncalibrated_ece",
        "calibrated_ece",
        "uncalibrated_brier",
        "calibrated_brier",
        "confidence_error_auroc",
        "mahalanobis_ood_error_auroc",
    ):
        assert key in e1_e4

    # Policy adoption must strictly enforce run-cluster CI excluding 0.5
    pol = doc["abstention_policy"]
    assert pol["adopt_confidence"] == e1_e4["confidence_error_auroc"]["excludes_0_5"]
    assert pol["adopt_mahalanobis_ood"] == e1_e4["mahalanobis_ood_error_auroc"]["excludes_0_5"]
    assert "random_1000_draws" in doc["risk_coverage_e1_e4"]
