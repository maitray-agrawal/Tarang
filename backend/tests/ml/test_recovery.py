"""Unit tests for the RecoveryStateMachine (FAILED -> PROBATION -> RESTORING -> HEALTHY)."""

from __future__ import annotations

import json
from pathlib import Path

from app.schemas import FailureType, Modality, RecoveryPhase
from app.sensor_intelligence.recovery import (
    PROBATION_WINDOW_TARGET,
    RESTORING_WEIGHT_SCHEDULE,
    ModalityRecoveryTracker,
    RecoveryStateMachine,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _clean_dna() -> dict[str, float]:
    return {"drift_mean_z": 0.2, "drift_slope_z": 0.1}


def test_recovery_full_handshake_exact_n5_and_ramp_schedule() -> None:
    tracker = ModalityRecoveryTracker(modality=Modality.ACOUSTIC)
    tracker.mark_failed(reason="Acoustic noise 1.0")
    assert tracker.phase == RecoveryPhase.FAILED
    assert tracker.weight_multiplier == 0.0

    phase = tracker.start_reconnect()
    assert phase == RecoveryPhase.PROBATION
    assert tracker.weight_multiplier == 0.0

    # First 4 clean windows stay in PROBATION with weight multiplier 0.0
    for step_idx in range(1, PROBATION_WINDOW_TARGET):
        evt = tracker.step(
            reliability=0.92,
            failure_type=FailureType.NONE.value,
            signal_dna_features=_clean_dna(),
        )
        assert evt["phase"] == RecoveryPhase.PROBATION.value
        assert evt["probation_streak"] == step_idx
        assert evt["weight_multiplier"] == 0.0

    # 5th clean window advances PROBATION -> RESTORING at 0.25
    evt5 = tracker.step(
        reliability=0.94,
        failure_type=FailureType.NONE.value,
        signal_dna_features=_clean_dna(),
    )
    assert evt5["phase"] == RecoveryPhase.RESTORING.value
    assert evt5["weight_multiplier"] == RESTORING_WEIGHT_SCHEDULE[0]

    observed_weights = [evt5["weight_multiplier"]]
    for _expected in RESTORING_WEIGHT_SCHEDULE[1:]:
        evt_r = tracker.step(
            reliability=0.95,
            failure_type=FailureType.NONE.value,
            signal_dna_features=_clean_dna(),
        )
        assert evt_r["phase"] == RecoveryPhase.RESTORING.value
        observed_weights.append(evt_r["weight_multiplier"])

    assert tuple(observed_weights) == RESTORING_WEIGHT_SCHEDULE

    # Next clean window completes RESTORING -> HEALTHY
    evt_done = tracker.step(
        reliability=0.95,
        failure_type=FailureType.NONE.value,
        signal_dna_features=_clean_dna(),
    )
    assert evt_done["phase"] == RecoveryPhase.HEALTHY.value
    assert evt_done["weight_multiplier"] == 1.0
    assert tracker.last_transition_ms is not None and tracker.last_transition_ms >= 0.0


def test_recovery_rolls_back_on_failed_probation_or_drift_during_restoring() -> None:
    sm = RecoveryStateMachine()
    sm.mark_failed(Modality.VIBRATION, reason="Dropped")
    sm.start_reconnect(Modality.VIBRATION)

    # 3 clean windows then a drifted window inside PROBATION -> immediate rollback to FAILED
    for _ in range(3):
        sm.step_modality(
            Modality.VIBRATION,
            reliability=0.90,
            failure_type=FailureType.NONE.value,
            signal_dna_features=_clean_dna(),
        )
    rb1 = sm.step_modality(
        Modality.VIBRATION,
        reliability=0.80,  # high apparent score, but drift_mean_z exceeds bound!
        failure_type=FailureType.NONE.value,
        signal_dna_features={"drift_mean_z": 3.8, "drift_slope_z": 0.4},
    )
    assert rb1["rolled_back"] is True
    assert rb1["phase"] == RecoveryPhase.FAILED.value
    assert rb1["weight_multiplier"] == 0.0
    assert rb1["rollback_count"] == 1

    # Reconnect cleanly past probation into RESTORING, then fail on step 2 (0.50 -> rollback)
    sm.start_reconnect(Modality.VIBRATION)
    for _ in range(PROBATION_WINDOW_TARGET):
        sm.step_modality(
            Modality.VIBRATION,
            reliability=0.92,
            failure_type=FailureType.NONE.value,
            signal_dna_features=_clean_dna(),
        )
    assert sm.tracker(Modality.VIBRATION).phase == RecoveryPhase.RESTORING
    rb2 = sm.step_modality(
        Modality.VIBRATION,
        reliability=0.30,
        failure_type=FailureType.DRIFT.value,
        signal_dna_features={"drift_mean_z": 4.2, "drift_slope_z": 3.0},
    )
    assert rb2["rolled_back"] is True
    assert rb2["phase"] == RecoveryPhase.FAILED.value
    assert rb2["weight_multiplier"] == 0.0
    assert rb2["rollback_count"] == 2


def test_e6_e7_dev_report_contracts_and_false_restore() -> None:
    report_path = REPO_ROOT / "ml" / "results" / "recovery_e6_e7_dev.json"
    assert report_path.exists(), f"Missing {report_path}"
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["dev_runs_only"] is True
    assert rep["excluded_test_runs"] == ["dataset4", "dataset5"]
    e6 = rep["E6_recovery_latency_and_stability"]
    assert e6["mean_latency_windows"] >= 8.0
    assert e6["mean_latency_wall_ms"] >= 0.0
    e7 = rep["E7_drifted_sensor_false_restore"]
    assert e7["n_trials"] == 9
    assert e7["false_restore_rate"] == 0.0
