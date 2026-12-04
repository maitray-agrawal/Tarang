from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.core.config import Settings
from app.main import create_app, resolve_replay_source_mode
from app.schemas import (
    HealthResponse,
    MachineInfo,
    Modality,
    ModalityStatus,
    Source,
    StreamFrame,
    SystemEvent,
    TrustEnvelope,
)
from app.services.dataset_source import DatasetFrameSource
from app.services.replay import DevFrameSource

EXPECTED_TABLES = {
    "machines",
    "runs",
    "signal_windows",
    "predictions",
    "evidence_items",
    "system_events",
    "failure_scenarios",
    "experiment_runs",
    "model_versions",
}


def _dev_client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_api.db"
    application = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="dev",
            REPLAY_SOURCE="dev",
            CORS_ORIGINS="http://localhost:5173",
        )
    )
    return TestClient(application)


def test_sqlite_tables_created_on_startup(tmp_path: Path) -> None:
    """Verify Alembic-free startup creates all 9 required SQLAlchemy 2 tables."""
    with _dev_client(tmp_path) as client:
        inspector = inspect(client.app.state.engine)
        assert EXPECTED_TABLES.issubset(set(inspector.get_table_names()))


def test_health_and_cors(tmp_path: Path) -> None:
    """Verify /health matches HealthResponse and CORS headers apply."""
    with _dev_client(tmp_path) as client:
        resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        parsed = HealthResponse.model_validate(resp.json())
        assert parsed.status == "ok"


def test_machines_runs_and_replay_controls(tmp_path: Path) -> None:
    """Verify /api/machines, /api/runs, and replay start/pause/resume/seek."""
    with _dev_client(tmp_path) as client:
        m_resp = client.get("/api/machines")
        assert m_resp.status_code == 200
        machines = [MachineInfo.model_validate(item) for item in m_resp.json()]
        assert len(machines) >= 1

        r_resp = client.get("/api/runs")
        assert r_resp.status_code == 200
        runs = r_resp.json()
        assert len(runs) >= 1
        assert runs[0]["synthetic_dev"] is True
        assert runs[0]["data_origin"] == "replay"

        start_resp = client.post(
            "/api/replay/start",
            json={"run_id": runs[0]["run_id"], "speed": 2.0},
        )
        assert start_resp.status_code == 200
        assert start_resp.json()["data_origin"] == "replay"

        pause_resp = client.post("/api/replay/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["paused"] is True

        resume_resp = client.post("/api/replay/resume")
        assert resume_resp.status_code == 200
        assert resume_resp.json()["paused"] is False

        seek_resp = client.post("/api/replay/seek", json={"seq": 5})
        assert seek_resp.status_code == 200
        assert seek_resp.json()["seq"] == 5


def test_sensors_fusion_trust_and_events_validate_schemas(tmp_path: Path) -> None:
    """Verify /api/{sensors/health,fusion/weights,trust/latest,events} conform to schemas."""
    with _dev_client(tmp_path) as client:
        s_resp = client.get("/api/sensors/health")
        assert s_resp.status_code == 200
        modalities = [ModalityStatus.model_validate(item) for item in s_resp.json()]
        mtc = next(m for m in modalities if m.modality == Modality.MTCONNECT)
        assert mtc.weight == 0.0
        physical_sum = sum(m.weight for m in modalities if m.modality != Modality.MTCONNECT)
        assert physical_sum == pytest.approx(1.0, abs=1e-4)

        w_resp = client.get("/api/fusion/weights")
        assert w_resp.status_code == 200
        w_body = w_resp.json()
        assert w_body["weights"]["mtconnect"] == 0.0
        assert len(w_body["history"]) >= 1

        t_resp = client.get("/api/trust/latest")
        assert t_resp.status_code == 200
        trust = TrustEnvelope.model_validate(t_resp.json())
        assert trust.data_origin == Source.REPLAY
        assert "synthetic_dev" in trust.model_version

        e_resp = client.get("/api/events?limit=10")
        assert e_resp.status_code == 200
        events = [SystemEvent.model_validate(item) for item in e_resp.json()]
        assert len(events) >= 1


def test_experiments_and_422_error_envelopes(tmp_path: Path) -> None:
    """Verify /api/experiments serves ExperimentResult JSONs and 422/404 use standard envelope."""
    with _dev_client(tmp_path) as client:
        exp_resp = client.get("/api/experiments")
        assert exp_resp.status_code == 200
        exps = exp_resp.json()
        assert len(exps) >= 1

        not_found = client.get("/api/experiments/nonexistent_exp")
        assert not_found.status_code == 404
        assert not_found.json()["error"]["code"] == "not_found"

        val_resp = client.post("/api/replay/seek", json={"seq": -1})
        assert val_resp.status_code == 422
        assert val_resp.json()["error"]["code"] == "validation_error"


def test_dev_frame_source_refuses_production(tmp_path: Path) -> None:
    """Verify DevFrameSource refuses prod and TARANG_ENV=prod enforces DatasetFrameSource."""
    with pytest.raises(RuntimeError):
        DevFrameSource("prod")
    with pytest.raises(RuntimeError):
        DevFrameSource("production")

    assert resolve_replay_source_mode("prod", "dev") == "dataset"
    assert resolve_replay_source_mode("production", "auto") == "dataset"

    # TARANG_ENV=prod resolves REPLAY_SOURCE='dev' -> dataset source using backend/demo_data
    db_file = tmp_path / "prod.db"
    prod_app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dev",
        )
    )
    assert isinstance(prod_app.state.replay_service._source, DatasetFrameSource)
    with TestClient(prod_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        runs = client.get("/api/runs").json()
        assert runs and all(r["synthetic_dev"] is False for r in runs)
        assert {r["run_id"] for r in runs}.issuperset({"dataset16", "dataset17", "dataset3"})

        trust_resp = client.get("/api/trust/latest")
        assert trust_resp.status_code == 200
        trust = trust_resp.json()
        assert trust["abstained"] is True
        assert trust["model_version"] == "tarang-dataset-availability-only"

    # Fail closed in prod if configured DATA_DIR is missing (never fall back to DevFrameSource)
    prod_missing_app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'prod_missing.db').as_posix()}",
            TARANG_ENV="prod",
            DATA_DIR=str(tmp_path / "does_not_exist"),
        )
    )
    with TestClient(prod_missing_app) as client:
        assert client.get("/health").status_code == 200
        trust_resp = client.get("/api/trust/latest")
        assert trust_resp.status_code == 503
        assert trust_resp.json()["error"]["code"] == "replay_source_unavailable"


def test_ws_stream_receives_multiple_schema_valid_frames(tmp_path: Path) -> None:
    """Verify WS /ws/stream accepts ping and emits >= 3 StreamFrames in dev mode."""
    with _dev_client(tmp_path) as client, client.websocket_connect("/ws/stream") as ws:
        frames: list[StreamFrame] = []
        ws.send_json({"op": "ping"})
        for _ in range(3):
            payload = ws.receive_json()
            frame = StreamFrame.model_validate(payload)
            assert frame.source == Source.REPLAY
            assert frame.data_origin == Source.REPLAY
            assert "synthetic_dev" in frame.run_id
            frames.append(frame)

        assert len(frames) >= 3
        assert frames[-1].seq > frames[0].seq
