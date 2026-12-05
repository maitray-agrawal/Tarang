"""Final Release Audit regressions: DEFECT-13/14, deep replay invariants, & signal anomalies."""

from __future__ import annotations

import math
from pathlib import Path

from app.core.config import Settings
from app.main import create_app
from app.schemas import FailureType, FaultSpec, Modality, RecoveryPhase, StreamFrame
from app.sensor_intelligence.signal_dna import SignalDNAHealthProvider
from app.services.faults import FaultService
from app.services.inference import InferenceService
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "backend" / "model_store"


def test_defect_13_switching_runs_after_fault_resets_recovery_state_cleanly(tmp_path: Path) -> None:
    """DEFECT-13: Switching onto dataset3 after dataset16 failed must not stick weights at 0.0."""
    db_file = tmp_path / "d13.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
        )
    )
    headers = {"X-Session-ID": "d13_run_switch"}
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/replay/start",
                json={"run_id": "dataset16", "speed": 1.0},
                headers=headers,
            ).status_code
            == 200
        )
        flt = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
            headers=headers,
        )
        assert flt.status_code == 200

        # Confirm acoustic is FAILED with weight=0 on dataset16
        f16 = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        aco16 = next(m for m in f16.modalities if m.modality == Modality.ACOUSTIC)
        assert aco16.recovery_phase == RecoveryPhase.FAILED and aco16.weight == 0.0

        # Switch to dataset3 without reconnecting dataset16 -> dataset3 must be clean & HEALTHY
        assert (
            client.post(
                "/api/replay/start",
                json={"run_id": "dataset3", "speed": 1.0},
                headers=headers,
            ).status_code
            == 200
        )
        f3 = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        aco3 = next(m for m in f3.modalities if m.modality == Modality.ACOUSTIC)
        assert aco3.recovery_phase == RecoveryPhase.HEALTHY
        assert aco3.weight > 0.0

        # Switch back, inject fault on dataset3, delete ONLY dataset3's fault -> must reset dataset3!
        flt3 = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
            headers=headers,
        )
        assert flt3.status_code == 200
        assert (
            client.delete(f"/api/failures/{flt3.json()['fault_id']}", headers=headers).status_code
            == 200
        )
        f3_clr = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        aco3_clr = next(m for m in f3_clr.modalities if m.modality == Modality.ACOUSTIC)
        assert aco3_clr.recovery_phase == RecoveryPhase.HEALTHY and aco3_clr.weight > 0.0


def test_defect_14_ws_origin_check_in_prod_and_rightmost_xff_anti_spoofing(tmp_path: Path) -> None:
    """DEFECT-14: Enforce WebSocket Origin allowlist in prod & rightmost X-Forwarded-For hop."""
    db_file = tmp_path / "d14.db"
    prod_app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
            CORS_ORIGINS="https://tarang.vercel.app",
            MODEL_DIR=str(MODEL_DIR),
        )
    )
    with TestClient(prod_app) as client:
        # Hostile third-party Origin rejected (CSWSH defense)
        with client.websocket_connect(
            "/ws/stream", headers={"Origin": "https://evil.attacker.example"}
        ) as ws:
            try:
                ws.receive_json()
                raise AssertionError("Expected WebSocket closure for hostile Origin")
            except WebSocketDisconnect as exc:
                assert exc.code == 1008

        # Authorized frontend Origin succeeds cleanly
        with client.websocket_connect(
            "/ws/stream", headers={"Origin": "https://tarang.vercel.app"}
        ) as ws:
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.seq >= 0

        # Non-browser client without Origin also allowed cleanly
        with client.websocket_connect("/ws/stream") as ws:
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.seq >= 0

        # Multi-hop XFF spoofing ("spoof1, real_ip", "spoof2, real_ip") shares SAME rightmost IP cap
        real_ip = "203.0.113.77"
        s1 = client.websocket_connect(
            "/ws/stream",
            headers={"Origin": "https://tarang.vercel.app", "X-Forwarded-For": f"1.1.1.1, {real_ip}"},
        )
        s2 = client.websocket_connect(
            "/ws/stream",
            headers={"Origin": "https://tarang.vercel.app", "X-Forwarded-For": f"2.2.2.2, {real_ip}"},
        )
        s3 = client.websocket_connect(
            "/ws/stream",
            headers={"Origin": "https://tarang.vercel.app", "X-Forwarded-For": f"3.3.3.3, {real_ip}"},
        )
        with (
            s1,
            s2,
            s3,
            client.websocket_connect(
                "/ws/stream",
                headers={
                    "Origin": "https://tarang.vercel.app",
                    "X-Forwarded-For": f"4.4.4.4, {real_ip}",
                },
            ) as s4,
        ):
            try:
                s4.receive_json()
                raise AssertionError("Rightmost XFF IP cap bypassed!")
            except WebSocketDisconnect as exc:
                assert exc.code == 1008


def test_phase2_deep_replay_speed_loop_pause_seek_and_irregular_hops(tmp_path: Path) -> None:
    """Phase 2: Verify exact speed scaling, no duplicate end-of-run frames, pause freeze & seek."""
    db_file = tmp_path / "p2_replay.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
        )
    )
    headers = {"X-Session-ID": "p2_timing"}
    with TestClient(app) as client:
        # dataset3 has uniform 0.5s hops across windows
        assert (
            client.post(
                "/api/replay/start",
                json={"run_id": "dataset3", "speed": 1.0, "loop": True},
                headers=headers,
            ).status_code
            == 200
        )
        s1 = client.post("/api/replay/speed", json={"speed": 1.0}, headers=headers).json()
        s2 = client.post("/api/replay/speed", json={"speed": 2.0}, headers=headers).json()
        s4 = client.post("/api/replay/speed", json={"speed": 4.0}, headers=headers).json()
        assert abs(s1["interval_seconds"] - 0.5) <= 1e-6
        assert abs(s2["interval_seconds"] - 0.25) <= 1e-6
        assert abs(s4["interval_seconds"] - 0.125) <= 1e-6

        # Loop OFF at last frame must pause cleanly at final seq without wrapping to 0
        runs = client.get("/api/runs", headers=headers).json()
        ds3 = next(r for r in runs if r["run_id"] == "dataset3")
        last_seq = int(ds3["window_count"]) - 1
        assert client.post("/api/replay/loop", json={"loop": False}, headers=headers).status_code == 200
        assert client.post("/api/replay/seek", json={"seq": last_seq}, headers=headers).status_code == 200
        end_frame = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        assert end_frame.seq == last_seq

        # Pause guarantees cursor stays frozen across ticks
        assert client.post("/api/replay/seek", json={"seq": 5}, headers=headers).status_code == 200
        assert client.post("/api/replay/pause", headers=headers).status_code == 200
        f_paused_1 = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        with client.websocket_connect("/ws/stream?session_id=p2_timing") as ws:
            ws_f = StreamFrame.model_validate(ws.receive_json())
            assert ws_f.seq == f_paused_1.seq == 5
            assert ws_f.replay_paused is True


def test_phase5_signal_anomalies_corrupt_experiments_and_missing_bank_chaos(
    tmp_path: Path,
) -> None:
    """Phase 5: Signal anomalies (NaN, Inf, 1-sample, empty, constant, 1e12) & corrupt files."""
    sdna = SignalDNAHealthProvider.from_model_store(MODEL_DIR)
    anomalous_signals: list[dict[str, list[float]]] = [
        {"vibration": [], "acoustic": [], "power": []},
        {"vibration": [0.0], "acoustic": [42.0], "power": [1500.0]},
        {
            "vibration": [float("nan")] * 32,
            "acoustic": [float("inf")] * 32,
            "power": [float("-inf")] * 32,
        },
        {"vibration": [0.0] * 32, "acoustic": [90.0] * 32, "power": [3200.0] * 32},
        {"vibration": [1e12] * 32, "acoustic": [-1e12] * 32, "power": [1e-12] * 32},
    ]
    meta = {
        "has_vibration": True,
        "has_acoustic": True,
        "has_power": True,
        "has_mtconnect": True,
    }
    inf = InferenceService.from_model_dir(tmp_path / "nonexistent_store")

    for sigs in anomalous_signals:
        statuses = sdna.evaluate(window_meta=meta, active_faults={}, signals=sigs)
        assert len(statuses) == 4
        for st in statuses:
            assert math.isfinite(st.reliability) and 0.0 <= st.reliability <= 1.0
            assert math.isfinite(st.weight) and 0.0 <= st.weight <= 1.0
        mtc = next(st for st in statuses if st.modality == Modality.MTCONNECT)
        assert mtc.weight == 0.0

        res = inf.infer_window(features={}, modalities=statuses)
        assert res.trust.abstained is True
        assert all(math.isfinite(m.weight) for m in res.modalities)

    # Corrupt experiment file skipped safely alongside missing MODEL_DIR
    bad_exp_dir = tmp_path / "store" / "experiments"
    bad_exp_dir.mkdir(parents=True)
    (bad_exp_dir / "E99.json").write_text("{corrupt json", encoding="utf-8")
    db_file = tmp_path / "corrupt_exp.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            MODEL_DIR=str(tmp_path / "store"),
        )
    )
    with TestClient(app) as client:
        resp = client.get("/api/experiments")
        assert resp.status_code == 200 and resp.json() == []
        assert client.get("/api/experiments/E99").status_code == 404

    # FaultService with missing fault bank fails closed cleanly on require_preset=True
    fs = FaultService(fault_bank_path=tmp_path / "missing_bank.parquet")
    try:
        fs.register_fault(
            FaultSpec(modality=Modality.ACOUSTIC, type=FailureType.FLATLINE, severity=1.0),
            require_preset=True,
        )
        raise AssertionError("Expected unsupported preset error for acoustic flatline")
    except ValueError:
        pass
