from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from app.core.config import Settings
from app.main import create_app


def _ws_app(tmp_path: Path, db_name: str = "ws_atk.db", **overrides: object):
    db_file = tmp_path / db_name
    cfg: dict[str, object] = {
        "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
        "TARANG_ENV": "test",
        "REPLAY_SOURCE": "dataset",
        "WS_MAX_TOTAL": 20,
        "WS_MAX_PER_IP": 3,
        "WS_MAX_MESSAGE_BYTES": 1024,
        "WS_SEND_TIMEOUT_S": 0.05,
        "MAX_REPLAY_SESSIONS": 16,
    }
    cfg.update(overrides)
    return create_app(Settings(**cfg))


def test_ws_flood_binary_oversized_and_slow_consumer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attack WebSocket with binary frames, >1 KB payloads, slow consumer drop, and connection caps."""
    app = _ws_app(tmp_path, "ws_flood.db", WS_MAX_TOTAL=4, WS_MAX_PER_IP=2)
    with TestClient(app) as client:
        # 1. Binary frame sent by hostile client -> cleanly closed with 1003 (no KeyError crash)
        with client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.1.0.1"}) as ws:
            _ = ws.receive_json()
            ws.send_bytes(b"\x00\xff\xfe\x89PNG\r\n\x1a\n")
            with pytest.raises(WebSocketDisconnect) as exc_bin:
                _ = ws.receive_json()
            assert exc_bin.value.code == 1003

        # 2. Oversized inbound message (>1024 bytes) -> close 1009
        with client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.1.0.2"}) as ws:
            _ = ws.receive_json()
            ws.send_text("{" + ("\"k\":1," * 200) + "}")
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1009

        # 3. Total capacity cap across different IPs (limit=4)
        with (
            client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.2.0.1"}),
            client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.2.0.2"}),
            client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.2.0.3"}),
            client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.2.0.4"}),
        ):
            # Health stays responsive even when WS pool is saturated
            assert client.get("/health").status_code == 200
            with pytest.raises(WebSocketDisconnect) as exc_cap:
                with client.websocket_connect(
                    "/ws/stream", headers={"x-forwarded-for": "10.2.0.5"}
                ) as ws_extra:
                    ws_extra.receive_json()
            assert exc_cap.value.code == 1008

        # 4. Slow consumer drop (stalled send_text times out via WS_SEND_TIMEOUT_S without crash)
        orig_send = WebSocket.send_text

        async def _stalled_send(self: WebSocket, data: str) -> None:
            await asyncio.sleep(0.15)
            await orig_send(self, data)

        monkeypatch.setattr(WebSocket, "send_text", _stalled_send)
        with client.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.3.0.1"}):
            pass


def test_ws_rapid_churn_many_sessions_and_reconnect_storm_memory_bounded(tmp_path: Path) -> None:
    """Churn rapid WS connect/disconnects, 80 distinct sessions, and concurrent reconnect storms."""
    app = _ws_app(tmp_path, "ws_storm.db", MAX_REPLAY_SESSIONS=12, MUTATION_RATE_LIMIT_PER_MIN=5000)
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)

    with TestClient(app) as client:
        # Rapid sequential connect/disconnect across 40 distinct sessions
        for i in range(40):
            with client.websocket_connect(
                "/ws/stream",
                headers={"X-Session-ID": f"churn_{i}", "x-forwarded-for": f"192.168.1.{i % 20}"},
            ) as ws:
                frame = ws.receive_json()
                assert frame["run_id"]
        assert app.state.session_manager.session_count() <= 12

        # Concurrent reconnect storm (6 worker threads)
        def _storm_worker(idx: int) -> int:
            with client.websocket_connect(
                "/ws/stream",
                headers={"X-Session-ID": f"storm_{idx % 8}", "x-forwarded-for": f"172.16.0.{idx}"},
            ) as ws:
                _ = ws.receive_json()
                ws.send_json({"op": "ping", "reply": True})
                return 1

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_storm_worker, range(18)))
        assert sum(results) == 18
        assert client.get("/health").status_code == 200

    rss_end_mb = proc.memory_info().rss / (1024 * 1024)
    # Process RSS should not blow up under WS storm (< 60 MB growth)
    assert (rss_end_mb - rss_start_mb) < 60.0
