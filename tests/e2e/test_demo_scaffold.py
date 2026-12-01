from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.main import create_app
from app.schemas import Source, StreamFrame, TrustEnvelope


def test_e2e_replay_and_stitch_manifest_scaffold(tmp_path: Path) -> None:
    """Exercise Day-1 replay API flow and verify P04 Stitch export manifest consistency."""
    manifest_path = REPO_ROOT / "frontend" / "design-export" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["project_id"] == "15119259959088132988"
    assert len(manifest["screens"]) == 8

    db_file = tmp_path / "e2e.db"
    application = create_app(
        Settings(DATABASE_URL=f"sqlite:///{db_file.as_posix()}", TARANG_ENV="test")
    )
    with TestClient(application) as client:
        assert client.get("/health").json()["status"] == "ok"
        runs = client.get("/api/runs").json()
        run_id = runs[0]["run_id"]
        assert client.post("/api/replay/start", json={"run_id": run_id, "speed": 1.0}).status_code == 200

        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json({"op": "ping"})
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.data_origin == Source.REPLAY

        trust = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert trust.data_origin == Source.REPLAY
        assert client.post("/api/replay/pause").json()["paused"] is True
        assert client.post("/api/replay/resume").json()["paused"] is False
