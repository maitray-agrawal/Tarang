from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.main import create_app
from app.schemas import StreamFrame


def test_two_clients_racing_same_run_and_fault_during_seek(tmp_path: Path) -> None:
    """Race two concurrent clients on the same session and inject faults mid-seek."""
    db_file = tmp_path / "race.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            MUTATION_RATE_LIMIT_PER_MIN=5000,
        )
    )
    shared_hdr = {"X-Session-ID": "shared_race_session"}

    with TestClient(app, raise_server_exceptions=False) as client:

        def _worker(step: int) -> int:
            if step % 3 == 0:
                r = client.post(
                    "/api/replay/start",
                    json={"run_id": "dataset16" if step % 2 == 0 else "dataset17", "speed": 2.0},
                    headers=shared_hdr,
                )
                return r.status_code
            if step % 3 == 1:
                r = client.post(
                    "/api/replay/seek",
                    json={"seq": step % 20},
                    headers=shared_hdr,
                )
                return r.status_code
            r = client.post(
                "/api/failures",
                json={"modality": "vibration", "type": "dropout", "severity": 1.0},
                headers=shared_hdr,
            )
            return r.status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            codes = list(pool.map(_worker, range(30)))

        # Zero unhandled server 500 crashes under race pressure
        assert all(c in {200, 422, 429} for c in codes), f"Unexpected status codes: {codes}"

        with client.websocket_connect("/ws/stream", headers=shared_hdr) as ws:
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.seq >= 0


def test_backend_restart_mid_stream_and_db_locked_chaos(tmp_path: Path, monkeypatch) -> None:
    """Verify clean resume across backend restarts and sanitized handling if DB locks/fails."""
    db_file = tmp_path / "restart.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    app1 = create_app(Settings(DATABASE_URL=db_url, TARANG_ENV="test", REPLAY_SOURCE="dataset"))
    with TestClient(app1) as c1:
        assert c1.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 0.5},
        ).status_code == 200
        assert c1.post("/api/replay/seek", json={"seq": 5}).status_code == 200

    # Simulate container restart against existing SQLite file
    app2 = create_app(Settings(DATABASE_URL=db_url, TARANG_ENV="test", REPLAY_SOURCE="dataset"))
    with TestClient(app2) as c2:
        assert c2.get("/health").json()["model_loaded"] is True
        assert c2.get("/api/trust/latest").status_code == 200

        # Simulate SQLite "database is locked" error on event persistence query
        def _db_locked(*_args, **_kwargs):
            raise OperationalError("SELECT 1", {}, Exception("database is locked"))

        monkeypatch.setattr(app2.state.repository, "list_events", _db_locked)
        # Note: use non-exception-raising client so 500 envelope hygiene is tested
    with TestClient(app2, raise_server_exceptions=False) as c2_err:
        res = c2_err.get("/api/events?limit=5")
        assert res.status_code == 500
        body = res.json()
        assert set(body["error"].keys()) == {"code", "message"}
        assert "sqlite:///" not in res.text
        assert "Traceback" not in res.text


def test_reconnect_enters_probation_and_utc_timestamps(
    tmp_path: Path, monkeypatch
) -> None:
    """Check UTC timestamps under non-UTC TZ and confirm recovery enters PROBATION (never HEALTHY)."""
    monkeypatch.setenv("TZ", "America/New_York")
    if hasattr(os, "environ"):
        pass

    db_file = tmp_path / "tz.db"
    app = create_app(
        Settings(DATABASE_URL=f"sqlite:///{db_file.as_posix()}", TARANG_ENV="test", REPLAY_SOURCE="dataset")
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream") as ws:
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.ts.tzinfo is not None
            assert frame.ts.utcoffset().total_seconds() == 0

        # Reconnect begins controlled PROBATION handshake (never skips straight to HEALTHY)
        rec = client.post("/api/recovery/reconnect", json={"modality": "vibration"})
        assert rec.status_code == 200
        assert rec.json() == {"modality": "vibration", "recovery_phase": "probation"}
