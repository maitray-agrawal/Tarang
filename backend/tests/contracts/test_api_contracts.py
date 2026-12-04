from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.schemas import (
    ExperimentResult,
    HealthResponse,
    MachineInfo,
    Modality,
    ModalityStatus,
    Source,
    StreamFrame,
    SystemEvent,
    TrustEnvelope,
)


def _client(tmp_path: Path, env: str = "test") -> TestClient:
    db_file = tmp_path / f"contracts_{env}.db"
    application = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV=env,
        )
    )
    return TestClient(application)


def test_rest_contract_endpoints_and_error_envelopes(tmp_path: Path) -> None:
    """Verify CONTRACTS.md REST payloads validate strictly against frozen Pydantic schemas."""
    with _client(tmp_path, "test") as client:
        health = HealthResponse.model_validate(client.get("/health").json())
        assert health.status == "ok"

        machines_resp = client.get("/api/machines")
        assert machines_resp.status_code == 200
        assert [MachineInfo.model_validate(m) for m in machines_resp.json()]

        runs_resp = client.get("/api/runs")
        assert runs_resp.status_code == 200
        runs = runs_resp.json()
        assert runs and all(r["data_origin"] == "replay" for r in runs)

        sensors_resp = client.get("/api/sensors/health")
        assert sensors_resp.status_code == 200
        statuses = [ModalityStatus.model_validate(s) for s in sensors_resp.json()]
        mtconnect = next(s for s in statuses if s.modality == Modality.MTCONNECT)
        assert mtconnect.weight == 0.0
        phys_sum = sum(s.weight for s in statuses if s.modality != Modality.MTCONNECT)
        assert phys_sum == pytest.approx(1.0, abs=1e-4)

        trust = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert trust.data_origin == Source.REPLAY

        events = [SystemEvent.model_validate(e) for e in client.get("/api/events").json()]
        assert len(events) >= 1

        # Error envelope parity on 422 and 404 + validated /api/experiments payloads
        bad_seek = client.post("/api/replay/seek", json={"seq": -5})
        assert bad_seek.status_code == 422
        assert set(bad_seek.json().get("error", {}).keys()) == {"code", "message"}

        exps_resp = client.get("/api/experiments")
        assert exps_resp.status_code == 200
        parsed_exps = [ExperimentResult.model_validate(item) for item in exps_resp.json()]
        assert len(parsed_exps) >= 1

        missing_exp = client.get("/api/experiments/does_not_exist")
        assert missing_exp.status_code == 404
        assert set(missing_exp.json().get("error", {}).keys()) == {"code", "message"}


def test_ws_stream_contract_and_ping_parity(tmp_path: Path) -> None:
    """Verify /ws/stream pushes schema-valid StreamFrames and handles ping."""
    with _client(tmp_path, "dev") as client, client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"op": "ping"})
        for _ in range(3):
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.source == Source.REPLAY
            assert frame.data_origin == Source.REPLAY
