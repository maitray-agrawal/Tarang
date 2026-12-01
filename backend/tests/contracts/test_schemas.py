from __future__ import annotations

from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    ExperimentResult,
    FailureType,
    FaultCreatedResponse,
    FaultSpec,
    GhostStatus,
    HealthResponse,
    MachineInfo,
    MachineState,
    Modality,
    ModalityStatus,
    Provenance,
    ReconnectRequest,
    ReconnectResponse,
    RecoveryPhase,
    RecoveryStatusItem,
    Source,
    StreamFrame,
    SystemEvent,
    TrustEnvelope,
)


def test_enums_are_lowercase_str_enums() -> None:
    """Verify all contract enums inherit from str and use lowercase values."""
    assert Modality.VIBRATION == "vibration"
    assert Modality.POWER == "power"
    assert Availability.OBSERVED == "observed"
    assert Provenance.INFERRED == "inferred"
    assert FailureType.DROPOUT == "dropout"
    assert MachineState.DEFECTIVE_TOOL == "defective_tool"
    assert RecoveryPhase.PROBATION == "probation"
    assert Source.REPLAY == "replay"
    assert EventLevel.WARN == "warn"
    assert EventKind.ABSTAIN == "abstain"


def test_round_trip_status_and_health() -> None:
    """Round-trip HealthResponse, MachineInfo, and ModalityStatus."""
    health = HealthResponse.model_validate(
        {"status": "ok", "version": "0.1.0", "model_loaded": True}
    )
    assert HealthResponse.model_validate_json(health.model_dump_json()) == health

    machine = MachineInfo.model_validate(
        {"id": "vm20i", "spindle_rpm": 6000, "feed_mm_min": 1200, "tool": "healthy"}
    )
    assert MachineInfo.model_validate_json(machine.model_dump_json()) == machine

    modality_status = ModalityStatus.model_validate(
        {
            "modality": "vibration",
            "availability": "observed",
            "reliability": 0.98,
            "failure_type": "none",
            "recovery_phase": "healthy",
            "provenance": "observed",
            "weight": 0.42,
        }
    )
    assert (
        ModalityStatus.model_validate_json(modality_status.model_dump_json()) == modality_status
    )


def test_round_trip_trust_envelope() -> None:
    """Round-trip TrustEnvelope including data_origin."""
    trust = TrustEnvelope.model_validate(
        {
            "state": "normal",
            "probs": {"normal": 0.93, "abnormal": 0.05, "defective_tool": 0.02},
            "confidence": 0.942,
            "uncertainty": 0.068,
            "abstained": False,
            "abstain_reason": None,
            "observed_count": 3,
            "inferred_count": 0,
            "model_version": "tarang-0.1.0",
            "data_origin": "replay",
        }
    )
    assert trust.data_origin == Source.REPLAY
    assert TrustEnvelope.model_validate_json(trust.model_dump_json()) == trust


def test_round_trip_stream_frame_and_events() -> None:
    """Round-trip StreamFrame, SystemEvent, and GhostStatus."""
    frame = StreamFrame.model_validate(
        {
            "seq": 120,
            "ts": "2026-12-03T10:00:12Z",
            "run_id": "r07",
            "window_id": "r07-000120",
            "source": "replay",
            "data_origin": "replay",
            "machine": {
                "id": "vm20i",
                "spindle_rpm": 6000,
                "feed_mm_min": 1200,
                "tool": "healthy",
            },
            "modalities": [
                {
                    "modality": "vibration",
                    "availability": "missing",
                    "reliability": 0.0,
                    "failure_type": "dropout",
                    "recovery_phase": "failed",
                    "provenance": "inferred",
                    "weight": 0.15,
                }
            ],
            "trust": {
                "state": "normal",
                "probs": {"normal": 0.90, "abnormal": 0.07, "defective_tool": 0.03},
                "confidence": 0.90,
                "uncertainty": 0.14,
                "abstained": False,
                "abstain_reason": None,
                "observed_count": 2,
                "inferred_count": 1,
                "model_version": "tarang-0.1.0",
                "data_origin": "replay",
            },
            "signals": {"vibration": [0.1, -0.2], "acoustic": [0.05], "power": [2150.0]},
            "ghost": {"modality": "vibration", "inferred": True, "uncertainty": 0.21},
            "events": [
                {
                    "ts": "2026-12-03T10:00:12Z",
                    "level": "warn",
                    "modality": "acoustic",
                    "message": "Acoustic noise spike",
                    "kind": "failure",
                }
            ],
        }
    )
    assert isinstance(frame.ghost, GhostStatus)
    assert isinstance(frame.events[0], SystemEvent)
    assert StreamFrame.model_validate_json(frame.model_dump_json()) == frame


def test_round_trip_faults_and_recovery() -> None:
    """Round-trip FaultSpec, FaultCreatedResponse, Reconnect*, and RecoveryStatusItem."""
    fault = FaultSpec.model_validate(
        {
            "modality": "vibration",
            "type": "dropout",
            "severity": 1.0,
            "start_s": 0,
            "duration_s": 30,
            "seed": 42,
        }
    )
    assert FaultSpec.model_validate_json(fault.model_dump_json()) == fault

    created = FaultCreatedResponse.model_validate({"fault_id": "flt-001"})
    assert FaultCreatedResponse.model_validate_json(created.model_dump_json()) == created

    req = ReconnectRequest.model_validate({"modality": "vibration"})
    assert ReconnectRequest.model_validate_json(req.model_dump_json()) == req

    resp = ReconnectResponse.model_validate(
        {"modality": "vibration", "recovery_phase": "probation"}
    )
    assert ReconnectResponse.model_validate_json(resp.model_dump_json()) == resp

    status = RecoveryStatusItem.model_validate(
        {"modality": "vibration", "recovery_phase": "restoring", "ghost_error": 0.045}
    )
    assert RecoveryStatusItem.model_validate_json(status.model_dump_json()) == status


def test_round_trip_experiment_result() -> None:
    """Round-trip ExperimentResult."""
    metric = {"mean": 0.91, "std": 0.02}
    exp = ExperimentResult.model_validate(
        {
            "id": "E2",
            "name": "Vibration missing",
            "seeds": 5,
            "rows": [
                {
                    "method": "proposed",
                    "macro_f1": metric,
                    "pr_auc": metric,
                    "ece": {"mean": 0.03, "std": 0.01},
                    "brier": {"mean": 0.08, "std": 0.01},
                    "coverage": {"mean": 0.88, "std": 0.02},
                    "selective_risk": {"mean": 0.04, "std": 0.01},
                    "retention": {"mean": 0.95, "std": 0.02},
                }
            ],
            "risk_coverage": [{"method": "proposed", "points": [[1.0, 0.09], [0.88, 0.04]]}],
            "config_hash": "abc123",
            "created_at": "2026-12-01T15:00:00Z",
        }
    )
    assert ExperimentResult.model_validate_json(exp.model_dump_json()) == exp
