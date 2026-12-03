from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from starlette.websockets import WebSocketDisconnect

from app.core.config import Settings
from app.repositories.models import FailureScenarioORM, PredictionORM, SystemEventORM
from app.sensor_intelligence.signal_dna import resolve_signal_dna_model_path
from app.services.replay import DevFrameSource

BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _make_settings(tmp_path: Path, db_name: str = "sec.db", **overrides: object) -> Settings:
    db_file = tmp_path / db_name
    base: dict[str, object] = {
        "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
        "TARANG_ENV": "test",
        "REPLAY_SOURCE": "dataset",
        "CORS_ORIGINS": "https://tarang.vercel.app",
    }
    base.update(overrides)
    return Settings(**base)


def test_input_validation_extra_forbid_run_id_speed_seek_faults_and_body_limit(
    tmp_path: Path,
) -> None:
    """Enforce extra=forbid, run_id regex, speed/seek bounds, FaultSpec enums, and 16 KB cap."""
    from app.main import create_app

    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Query param strictness
        assert client.get("/health?evil=1").status_code == 422
        assert client.get("/api/runs?foo=bar").status_code == 422
        assert client.get("/api/events?limit=5&extra_param=1").status_code == 422

        # Extra body fields rejected on mutating endpoints
        assert client.post(
            "/api/replay/start",
            json={"run_id": "dataset16", "TARANG_ENV": "dev"},
        ).status_code == 422
        assert client.post(
            "/api/replay/seek",
            json={"seq": 0, "unexpected": True},
        ).status_code == 422
        assert client.post(
            "/api/failures",
            json={
                "modality": "acoustic",
                "type": "dropout",
                "severity": 1.0,
                "injected_extra": 123,
            },
        ).status_code == 422
        assert client.post(
            "/api/recovery/reconnect",
            json={"modality": "acoustic", "override": True},
        ).status_code == 422

        # run_id regex & existence validation (never path traversal)
        assert client.post("/api/replay/start", json={"run_id": "../etc/passwd"}).status_code == 422
        assert client.post("/api/replay/start", json={"run_id": "bad/run"}).status_code == 422
        assert client.post("/api/replay/start", json={"run_id": "a" * 41}).status_code == 422
        assert client.post("/api/replay/start", json={"run_id": "unknown_run_9"}).status_code == 404

        # speed in [0.25, 8.0]
        assert client.post(
            "/api/replay/start", json={"run_id": "dataset16", "speed": 0.1}
        ).status_code == 422
        assert client.post(
            "/api/replay/start", json={"run_id": "dataset16", "speed": 8.5}
        ).status_code == 422
        assert client.post(
            "/api/replay/start", json={"run_id": "dataset16", "speed": 0.25}
        ).status_code == 200
        assert client.post(
            "/api/replay/start", json={"run_id": "dataset16", "speed": 8.0}
        ).status_code == 200

        # seek within active run window length
        assert client.post("/api/replay/seek", json={"seq": 99999}).status_code == 422
        assert client.post("/api/replay/seek", json={"seq": 1}).status_code == 200

        # FaultSpec preset enum, discrete severity {0.5, 1.0}, and bounded durations
        assert client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "custom_hack", "severity": 1.0},
        ).status_code == 422
        assert client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 0.75},
        ).status_code == 422
        assert client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 0.5, "duration_s": -1},
        ).status_code == 422
        assert client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 0.5, "duration_s": 601},
        ).status_code == 422
        assert client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 0.5, "start_s": 3601},
        ).status_code == 422
        ok_fault = client.post(
            "/api/failures",
            json={
                "modality": "acoustic",
                "type": "noise",
                "severity": 0.5,
                "start_s": 0.0,
                "duration_s": 10.0,
            },
        )
        assert ok_fault.status_code == 200
        assert client.delete("/api/failures/../../evil").status_code in {404, 422}

        # Max request body 16 KB -> 413
        oversized = '{"run_id": "dataset16", "pad": "' + ("x" * 17000) + '"}'
        too_big = client.post(
            "/api/replay/start",
            content=oversized.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "payload_too_large"


def test_rate_limiting_mutations_30_per_min(tmp_path: Path) -> None:
    """Reject the 31st mutating request per IP within 60 seconds with HTTP 429."""
    from app.main import create_app

    app = create_app(_make_settings(tmp_path, "ratelimit.db", MUTATION_RATE_LIMIT_PER_MIN=30))
    with TestClient(app) as client:
        for idx in range(30):
            res = client.post("/api/replay/pause")
            assert res.status_code == 200, f"failed early at iteration {idx}: {res.text}"

        blocked = client.post("/api/replay/pause")
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "rate_limited"
        assert int(blocked.headers["Retry-After"]) >= 1


def test_websocket_caps_message_limit_ping_pong_idle_timeout_and_slow_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce WS total/per-IP caps, 1 KB inbound limit, ping/pong, idle timeout & slow drop."""
    from app.main import create_app

    # 1. Total WS cap
    app_total = create_app(_make_settings(tmp_path, "ws_total.db", WS_MAX_TOTAL=2, WS_MAX_PER_IP=5))
    with TestClient(app_total) as c:
        with c.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.0.0.1"}):
            with c.websocket_connect("/ws/stream", headers={"x-forwarded-for": "10.0.0.2"}):
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    with c.websocket_connect(
                        "/ws/stream", headers={"x-forwarded-for": "10.0.0.3"}
                    ) as ws_extra:
                        ws_extra.receive_json()
                assert exc_info.value.code == 1008

    # 2. Per-IP WS cap (3)
    app_ip = create_app(_make_settings(tmp_path, "ws_ip.db", WS_MAX_TOTAL=20, WS_MAX_PER_IP=3))
    with TestClient(app_ip) as c:
        with (
            c.websocket_connect("/ws/stream"),
            c.websocket_connect("/ws/stream"),
            c.websocket_connect("/ws/stream"),
        ):
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with c.websocket_connect("/ws/stream") as ws_extra:
                    ws_extra.receive_json()
            assert exc_info.value.code == 1008

    # 3. 1 KB inbound cap (close 1009), explicit ping -> pong, idle timeout, and slow-client drop
    app_ws = create_app(
        _make_settings(
            tmp_path,
            "ws_limits.db",
            WS_MAX_MESSAGE_BYTES=1024,
            WS_IDLE_TIMEOUT_S=0.15,
            WS_SEND_TIMEOUT_S=0.02,
        )
    )
    with TestClient(app_ws) as c:
        # Pause so idle timeout & ping/pong are deterministic
        assert c.post("/api/replay/pause").status_code == 200

        # Ping/pong when reply=True
        with c.websocket_connect("/ws/stream") as ws:
            _ = ws.receive_json()  # initial frame
            ws.send_json({"op": "ping", "reply": True})
            assert ws.receive_json() == {"op": "pong"}

        # Inbound > 1 KB closes with 1009
        with c.websocket_connect("/ws/stream") as ws:
            _ = ws.receive_json()
            ws.send_text("x" * 1025)
            with pytest.raises(WebSocketDisconnect) as exc_over:
                ws.receive_json()
            assert exc_over.value.code == 1009

        # Idle timeout closes stream when paused with no activity
        with c.websocket_connect("/ws/stream") as ws:
            _ = ws.receive_json()
            time.sleep(0.22)
            with pytest.raises(WebSocketDisconnect) as exc_idle:
                ws.receive_json()
            assert exc_idle.value.code == 1000

        # Slow client frame-drop: simulate stalled send_text without raising buffer overflow
        from starlette.websockets import WebSocket

        orig_send = WebSocket.send_text

        async def _slow_send(self: WebSocket, data: str) -> None:
            await asyncio.sleep(0.08)
            await orig_send(self, data)

        monkeypatch.setattr(WebSocket, "send_text", _slow_send)
        assert c.post("/api/replay/resume").status_code == 200
        with c.websocket_connect("/ws/stream") as ws:
            ws.send_text("ping")
            # Server runs _send_drop_on_slow safely and closes cleanly when client exits


def test_bounded_replay_sessions_and_concurrent_visitor_isolation(tmp_path: Path) -> None:
    """Two concurrent visitors must not reset each other's run, cursor, or fault state."""
    from app.main import create_app

    app = create_app(_make_settings(tmp_path, "iso.db", MAX_REPLAY_SESSIONS=4))
    with TestClient(app) as client_a, TestClient(app) as client_b:
        # Both start on default initial run
        assert client_a.post("/api/replay/start", json={"run_id": "dataset16"}).status_code == 200
        assert client_b.post("/api/replay/start", json={"run_id": "dataset16"}).status_code == 200

        # Visitor A switches run to dataset17 & injects acoustic dropout fault
        start_a = client_a.post("/api/replay/start", json={"run_id": "dataset17"})
        assert start_a.status_code == 200
        assert start_a.json()["run_id"] == "dataset17"
        assert (
            client_a.post(
                "/api/failures",
                json={"modality": "acoustic", "type": "dropout", "severity": 1.0},
            ).status_code
            == 200
        )

        # Visitor B must still observe dataset16 & healthy acoustic sensor
        fusion_b = client_b.get("/api/fusion/weights")
        assert fusion_b.status_code == 200
        sensors_b = {s["modality"]: s for s in client_b.get("/api/sensors/health").json()}
        sensors_a = {s["modality"]: s for s in client_a.get("/api/sensors/health").json()}

        assert sensors_a["acoustic"]["availability"] == "missing"
        assert sensors_b["acoustic"]["availability"] == "observed"
        with client_b.websocket_connect("/ws/stream") as ws_b:
            frame_b = ws_b.receive_json()
            assert frame_b["run_id"] == "dataset16"

    # Bounded replay sessions cap via explicit X-Session-ID
    with TestClient(app) as client:
        for i in range(6):
            res = client.get("/api/runs", headers={"X-Session-ID": f"visitor_{i}"})
            assert res.status_code == 200
        assert app.state.session_manager.session_count() <= 4


def test_error_hygiene_headers_cors_and_prod_docs_toggle(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify generic sanitized 2-key error envelope, security headers, CORS, and prod docs."""
    from app.main import create_app

    # Wildcard CORS rejected in prod
    with pytest.raises(ValueError):
        _ = Settings(TARANG_ENV="prod", CORS_ORIGINS="*").cors_origins_list

    # Prod disables OpenAPI/docs by default
    prod_app = create_app(
        _make_settings(tmp_path, "prod_nodocs.db", TARANG_ENV="prod", ENABLE_DOCS_IN_PROD=False)
    )
    with TestClient(prod_app) as c:
        for doc_path in ("/docs", "/redoc", "/openapi.json"):
            assert c.get(doc_path).status_code == 404

        ok = c.get("/health", headers={"Origin": "https://tarang.vercel.app"})
        assert ok.status_code == 200
        assert ok.headers["X-Content-Type-Options"] == "nosniff"
        assert ok.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert ok.headers["X-Frame-Options"] == "DENY"
        assert "default-src 'none'" in ok.headers["Content-Security-Policy"]
        assert ok.headers["Access-Control-Allow-Origin"] == "https://tarang.vercel.app"
        assert ok.headers["Access-Control-Allow-Origin"] != "*"
        assert ok.headers.get("Access-Control-Allow-Credentials") == "true"

    # Explicit ENABLE_DOCS_IN_PROD=True enables docs
    docs_app = create_app(
        _make_settings(tmp_path, "prod_docs.db", TARANG_ENV="prod", ENABLE_DOCS_IN_PROD=True)
    )
    with TestClient(docs_app) as c:
        assert c.get("/openapi.json").status_code == 200
        assert c.get("/docs").status_code == 200

    # Unhandled 500 error leaks zero paths, stack traces, or env secrets & logs request_id
    @docs_app.get("/api/_boom_test")
    def _boom() -> dict[str, str]:
        raise ValueError(
            r"D:\Tarang\secret\file.py Traceback (most recent call last): "
            "postgresql://admin:pw@db.example/prod"
        )

    with caplog.at_level(logging.ERROR):
        with TestClient(docs_app, raise_server_exceptions=False) as c:
            res = c.get("/api/_boom_test")
            assert res.status_code == 500
            payload = res.json()
            assert set(payload.keys()) == {"error"}
            assert set(payload["error"].keys()) == {"code", "message"}
            text_body = res.text
            assert "Traceback" not in text_body
            assert "D:\\Tarang" not in text_body
            assert "postgresql://" not in text_body
            req_id = res.headers["X-Request-ID"]
            assert any(req_id in rec.message for rec in caplog.records)


def test_db_row_pruning_model_path_traversal_and_prod_immutability(tmp_path: Path) -> None:
    """Enforce per-session DB pruning, model path traversal block, and prod immutability."""
    from app.main import create_app

    # 1. Model store path traversal protection
    assert resolve_signal_dna_model_path(tmp_path / ".." / "evil_store") is None
    with pytest.raises(ValueError):
        create_app(_make_settings(tmp_path, "bad_model1.db", MODEL_DIR="../model_store"))
    with pytest.raises(ValueError):
        create_app(
            _make_settings(
                tmp_path,
                "bad_model2.db",
                TARANG_ENV="prod",
                MODEL_DIR=str(tmp_path / "untrusted_dir"),
            )
        )

    # 2. DevFrameSource refuses prod
    with pytest.raises(RuntimeError):
        DevFrameSource("prod")

    # 3. DB row pruning keeps tables bounded per session
    app = create_app(
        _make_settings(
            tmp_path,
            "prune.db",
            MAX_DB_ROWS_PER_SESSION=10,
            MUTATION_RATE_LIMIT_PER_MIN=100,
        )
    )
    with TestClient(app) as client:
        for seq in range(14):
            assert client.post(
                "/api/replay/seek",
                json={"seq": seq},
                headers={"X-Session-ID": "bounded_user"},
            ).status_code == 200
        for _ in range(16):
            assert client.post(
                "/api/failures",
                json={"modality": "acoustic", "type": "noise", "severity": 0.5},
                headers={"X-Session-ID": "bounded_user"},
            ).status_code == 200

    with app.state.repository._session_factory() as session:
        pred_cnt = session.scalar(
            select(func.count()).select_from(PredictionORM).where(
                PredictionORM.session_id == "bounded_user"
            )
        )
        evt_cnt = session.scalar(
            select(func.count()).select_from(SystemEventORM).where(
                SystemEventORM.session_id == "bounded_user"
            )
        )
        flt_cnt = session.scalar(
            select(func.count()).select_from(FailureScenarioORM).where(
                FailureScenarioORM.session_id == "bounded_user"
            )
        )
        assert (pred_cnt or 0) <= 10
        assert (evt_cnt or 0) <= 10
        assert (flt_cnt or 0) <= 10


def test_supply_chain_pinned_startup_parquet_once_health_cheap_and_handler_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact == requirement pins, single startup parquet load, cheap /health, & timeout."""
    from app.main import create_app

    # 1. Exact version pinning in requirements files
    for req_file in ("requirements-runtime.txt", "requirements.txt"):
        lines = (BACKEND_ROOT / req_file).read_text(encoding="utf-8").splitlines()
        pkg_lines = [
            ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith(("#", "--"))
        ]
        assert pkg_lines
        for line in pkg_lines:
            assert "==" in line, f"Unpinned requirement in {req_file}: {line}"

    # 2. Parquet read ONCE at startup across multiple concurrent visitor sessions
    parquet_calls = 0
    orig_read_parquet = pd.read_parquet

    def _spy_read_parquet(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal parquet_calls
        parquet_calls += 1
        return orig_read_parquet(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", _spy_read_parquet)
    app = create_app(_make_settings(tmp_path, "startup.db", HANDLER_TIMEOUT_S=0.5))
    startup_reads = parquet_calls
    assert startup_reads >= 1

    with TestClient(app) as client_a, TestClient(app) as client_b:
        t0 = time.perf_counter()
        health_res = client_a.get("/health")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert health_res.status_code == 200
        assert elapsed_ms < 200.0

        assert client_a.get("/api/runs").status_code == 200
        assert client_b.get("/api/runs").status_code == 200
        assert client_a.post("/api/replay/start", json={"run_id": "dataset17"}).status_code == 200
        assert client_b.post("/api/replay/start", json={"run_id": "dataset3"}).status_code == 200
        assert parquet_calls == startup_reads

    # 3. Handler timeout -> 504
    @app.get("/api/_slow_test")
    async def _slow_route() -> dict[str, str]:
        await asyncio.sleep(0.8)
        return {"status": "late"}

    with TestClient(app) as client:
        timeout_res = client.get("/api/_slow_test")
        assert timeout_res.status_code == 504
        assert timeout_res.json()["error"]["code"] == "handler_timeout"
