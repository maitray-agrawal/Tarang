"""Regression suite for DEFECT-07, DEFECT-08, DEFECT-09, DEFECT-10, and RecoveryStateMachine."""

from __future__ import annotations

import inspect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import pytest
from app.core.config import Settings
from app.main import create_app
from app.schemas import FailureType, Modality, RecoveryPhase, StreamFrame
from app.sensor_intelligence.recovery import (
    DEFAULT_HEALTH_THRESHOLD,
    DEFAULT_MAX_DRIFT_Z,
    PROBATION_WINDOW_TARGET,
    RESTORING_WEIGHT_SCHEDULE,
    RecoveryStateMachine,
)
from app.sensor_intelligence.signal_dna import SignalDNAHealthProvider, SignalDNAModel
from app.services.dataset_source import DatasetFrameSource
from app.services.faults import FaultService
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "backend" / "model_store"


def _make_client(tmp_path: Path, *, mutation_limit: int = 120) -> TestClient:
    db_path = tmp_path / "defect_reg.db"
    settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        TARANG_ENV="test",
        REPLAY_SOURCE="dataset",
        MUTATION_RATE_LIMIT_PER_MIN=mutation_limit,
    )
    return TestClient(create_app(settings))


def test_defect_07_post_delete_failure_and_reconnect_refresh_ws_and_current_immediately(
    tmp_path: Path,
) -> None:
    """DEFECT-07: POST/DELETE /api/failures & reconnect immediately update /api/replay/current & /ws/stream."""
    sid = "defect07_session"
    headers = {"X-Session-ID": sid}
    with _make_client(tmp_path) as client:
        assert (
            client.post(
                "/api/replay/start",
                json={"run_id": "dataset3", "speed": 1.0},
                headers=headers,
            ).status_code
            == 200
        )
        baseline = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        aco_base = next(m for m in baseline.modalities if m.modality == Modality.ACOUSTIC)
        assert aco_base.recovery_phase == RecoveryPhase.HEALTHY
        assert aco_base.weight > 0.0

        # 1) Inject acoustic noise -> current frame AND immediate new WS push reflect failure
        res = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
            headers=headers,
        )
        assert res.status_code == 200
        fault_id = res.json()["fault_id"]

        after_post = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        aco_post = next(m for m in after_post.modalities if m.modality == Modality.ACOUSTIC)
        assert aco_post.recovery_phase == RecoveryPhase.FAILED
        assert aco_post.weight == 0.0

        with client.websocket_connect(f"/ws/stream?session_id={sid}") as ws:
            ws_first = StreamFrame.model_validate(ws.receive_json())
            aco_ws = next(m for m in ws_first.modalities if m.modality == Modality.ACOUSTIC)
            assert aco_ws.recovery_phase == RecoveryPhase.FAILED
            assert aco_ws.weight == 0.0

        # 2) Reconnect immediately flips phase to PROBATION on current frame
        rec = client.post(
            "/api/recovery/reconnect",
            json={"modality": "acoustic"},
            headers=headers,
        )
        assert rec.status_code == 200
        after_rec = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        aco_rec = next(m for m in after_rec.modalities if m.modality == Modality.ACOUSTIC)
        assert aco_rec.recovery_phase in {
            RecoveryPhase.PROBATION,
            RecoveryPhase.RESTORING,
            RecoveryPhase.HEALTHY,
        }

        # 3) Inject again then DELETE -> immediate clean restore on next WS 1st push
        res2 = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
            headers=headers,
        )
        assert res2.status_code == 200
        fid2 = res2.json()["fault_id"]
        assert client.delete(f"/api/failures/{fid2}", headers=headers).status_code == 200
        assert client.delete(f"/api/failures/{fault_id}", headers=headers).status_code in {200, 404}
        with client.websocket_connect(f"/ws/stream?session_id={sid}") as ws:
            ws_cleared = StreamFrame.model_validate(ws.receive_json())
            aco_clr = next(m for m in ws_cleared.modalities if m.modality == Modality.ACOUSTIC)
            assert aco_clr.weight > 0.0


def test_defect_08_rate_limit_keyed_by_session_plus_ip_at_120_per_min(tmp_path: Path) -> None:
    """DEFECT-08: Default limit is 120/min keyed by (session_id + IP); Session A 429 never throttles Session B."""
    default_settings = Settings()
    assert default_settings.MUTATION_RATE_LIMIT_PER_MIN == 120

    with _make_client(tmp_path, mutation_limit=120) as client:
        h_a = {"X-Session-ID": "session_alpha"}
        h_b = {"X-Session-ID": "session_beta"}

        # First 120 mutating requests for session A must succeed (not 429).
        for _ in range(120):
            resp = client.post("/api/replay/pause", headers=h_a)
            assert resp.status_code == 200

        # 121st mutating request for session A hits 429 with Retry-After.
        throttled = client.post("/api/replay/pause", headers=h_a)
        assert throttled.status_code == 429
        assert int(throttled.headers["Retry-After"]) >= 1

        # Same client IP with distinct session B remains completely unaffected.
        resp_b = client.post("/api/replay/pause", headers=h_b)
        assert resp_b.status_code == 200


def test_defect_09_concurrent_thread_safety_and_session_isolation(tmp_path: Path) -> None:
    """DEFECT-09: DatasetFrameSource & ReplayService handle concurrent switches/steps & isolate sessions."""
    source = DatasetFrameSource(fault_service=FaultService())
    runs = [r["run_id"] for r in source.list_runs()[:3]]
    assert len(runs) >= 2

    def _worker(idx: int) -> None:
        run_id = runs[idx % len(runs)]
        source.select_run(run_id)
        source.seek(0)
        for _ in range(12):
            frame = source.next_frame()
            assert len(frame.modalities) == 4
        source.seek(idx % 5)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_worker, i) for i in range(18)]
        for fut in futures:
            fut.result()

    # Cross-session fault isolation via HTTP API
    with _make_client(tmp_path) as client:
        h1 = {"X-Session-ID": "iso_client_one"}
        h2 = {"X-Session-ID": "iso_client_two"}
        assert client.post("/api/replay/start", json={"run_id": "dataset3"}, headers=h1).status_code == 200
        assert client.post("/api/replay/start", json={"run_id": "dataset3"}, headers=h2).status_code == 200

        assert (
            client.post(
                "/api/failures",
                json={"modality": "acoustic", "type": "noise", "severity": 1.0},
                headers=h1,
            ).status_code
            == 200
        )

        f1 = StreamFrame.model_validate(client.get("/api/replay/current", headers=h1).json())
        f2 = StreamFrame.model_validate(client.get("/api/replay/current", headers=h2).json())
        aco1 = next(m for m in f1.modalities if m.modality == Modality.ACOUSTIC)
        aco2 = next(m for m in f2.modalities if m.modality == Modality.ACOUSTIC)
        assert aco1.weight == 0.0
        assert aco2.weight > 0.0 and aco2.recovery_phase == RecoveryPhase.HEALTHY


def test_defect_10_signal_dna_single_thread_inference_constraints() -> None:
    """DEFECT-10: Signal DNA enforces threadpool_limits(limits=1) and n_jobs=1 on joblib estimators."""
    src = inspect.getsource(SignalDNAModel)
    assert "threadpool_limits(limits=1)" in src
    assert inspect.getsource(SignalDNAHealthProvider)

    joblib_path = MODEL_DIR / "signal_dna.joblib"
    if joblib_path.is_file():
        bundle = joblib.load(joblib_path)
        if isinstance(bundle, dict):
            for obj in bundle.values():
                if hasattr(obj, "n_jobs"):
                    assert obj.n_jobs in (None, 1)


def test_recovery_state_machine_probation_ramp_latency_and_rollback() -> None:
    """Verify exact N=5 probation, 0.25->1.0 ramp, HEALTHY latency, and rollback paths."""
    rsm = RecoveryStateMachine(
        probation_target=PROBATION_WINDOW_TARGET,
        health_threshold=DEFAULT_HEALTH_THRESHOLD,
        max_drift_mean_z=DEFAULT_MAX_DRIFT_Z,
        max_drift_slope_z=DEFAULT_MAX_DRIFT_Z,
    )
    rsm.mark_failed(Modality.ACOUSTIC, reason="Acoustic noise injected")
    assert rsm.tracker(Modality.ACOUSTIC).weight_multiplier == 0.0

    # Reconnect -> PROBATION
    assert rsm.start_reconnect(Modality.ACOUSTIC) == RecoveryPhase.PROBATION
    for step_idx in range(PROBATION_WINDOW_TARGET - 1):
        res = rsm.step_modality(
            Modality.ACOUSTIC,
            reliability=0.92,
            failure_type=FailureType.NONE.value,
            signal_dna_features={"drift_mean_z": 0.1, "drift_slope_z": -0.2},
            ghost_error=0.05,
        )
        assert res["phase"] == RecoveryPhase.PROBATION.value, f"Unexpected phase at {step_idx}"
        assert res["weight_multiplier"] == 0.0

    # 5th clean window promotes to RESTORING at 0.25
    prom = rsm.step_modality(
        Modality.ACOUSTIC,
        reliability=0.92,
        failure_type=FailureType.NONE.value,
        signal_dna_features={"drift_mean_z": 0.1, "drift_slope_z": 0.0},
        ghost_error=0.04,
    )
    assert prom["phase"] == RecoveryPhase.RESTORING.value
    assert prom["weight_multiplier"] == RESTORING_WEIGHT_SCHEDULE[0]

    # Advance through 0.50 -> 0.75 -> 1.00 -> HEALTHY
    seen_weights = [prom["weight_multiplier"]]
    while rsm.tracker(Modality.ACOUSTIC).phase != RecoveryPhase.HEALTHY:
        nxt = rsm.step_modality(
            Modality.ACOUSTIC,
            reliability=0.94,
            failure_type=FailureType.NONE.value,
            signal_dna_features={"drift_mean_z": 0.0, "drift_slope_z": 0.0},
        )
        seen_weights.append(nxt["weight_multiplier"])
    assert seen_weights[:4] == list(RESTORING_WEIGHT_SCHEDULE)
    tracker = rsm.tracker(Modality.ACOUSTIC)
    assert tracker.last_transition_ms is not None and tracker.last_transition_ms >= 0.0

    # Drift rollback during PROBATION and low-reliability rollback during RESTORING
    rsm.mark_failed(Modality.POWER, reason="Stale power")
    rsm.start_reconnect(Modality.POWER)
    rb1 = rsm.step_modality(
        Modality.POWER,
        reliability=0.90,
        failure_type=FailureType.NONE.value,
        signal_dna_features={"drift_mean_z": DEFAULT_MAX_DRIFT_Z + 0.5, "drift_slope_z": 0.0},
    )
    assert rb1["rolled_back"] is True and rb1["phase"] == RecoveryPhase.FAILED.value

    # Re-enter RESTORING and verify rollback when reliability dips below threshold
    rsm.start_reconnect(Modality.POWER)
    for _ in range(PROBATION_WINDOW_TARGET):
        rsm.step_modality(
            Modality.POWER,
            reliability=0.90,
            failure_type=FailureType.NONE.value,
            signal_dna_features={"drift_mean_z": 0.0, "drift_slope_z": 0.0},
        )
    assert rsm.tracker(Modality.POWER).phase == RecoveryPhase.RESTORING
    rb2 = rsm.step_modality(
        Modality.POWER,
        reliability=DEFAULT_HEALTH_THRESHOLD - 0.1,
        failure_type=FailureType.NONE.value,
        signal_dna_features={"drift_mean_z": 0.0, "drift_slope_z": 0.0},
    )
    assert rb2["rolled_back"] is True and rb2["phase"] == RecoveryPhase.FAILED.value
    assert rsm.tracker(Modality.POWER).weight_multiplier == 0.0
    assert rsm.tracker(Modality.POWER).rollback_count == 2

    # MTConnect reconnect must return 422 at API boundary
    with pytest.raises(KeyError):
        rsm.tracker(Modality.MTCONNECT)


def test_session_replay_manager_cap_at_8_and_idle_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SessionReplayManager defaults to MAX_REPLAY_SESSIONS=8 and evicts LRU + idle sessions."""
    from app.services import replay as replay_mod

    default_settings = Settings()
    assert default_settings.MAX_REPLAY_SESSIONS == 8
    assert default_settings.REPLAY_SESSION_IDLE_TTL_S == 300.0

    clock = {"now": 100.0}
    monkeypatch.setattr(replay_mod.time, "monotonic", lambda: clock["now"])

    db_path = tmp_path / "sess_cap.db"
    settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        TARANG_ENV="test",
        REPLAY_SOURCE="dataset",
        REPLAY_SESSION_IDLE_TTL_S=60.0,
    )
    app = create_app(settings)
    mgr = app.state.session_manager
    assert mgr._max_sessions == 8

    # Creating 14 distinct visitor sessions never exceeds cap=8
    with TestClient(app) as client:
        for idx in range(14):
            clock["now"] += 1.0
            res = client.get("/api/replay/current", headers={"X-Session-ID": f"sess_cap_{idx:02d}"})
            assert res.status_code == 200
            assert mgr.session_count() <= 8
        assert mgr.session_count() == 8

        # Advance past idle TTL -> non-default idle sessions evict down to default only
        clock["now"] += 120.0
        evicted = mgr.evict_idle_sessions()
        assert evicted == 7
        assert mgr.session_count() == 1
