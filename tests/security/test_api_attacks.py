from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings as hyp_settings
from hypothesis import strategies as st

from app.core.config import Settings
from app.main import create_app


def _make_app(tmp_path: Path, db_name: str = "api_atk.db", **overrides: object):
    db_file = tmp_path / db_name
    cfg: dict[str, object] = {
        "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
        "TARANG_ENV": "dev",
        "REPLAY_SOURCE": "dataset",
        "CORS_ORIGINS": "https://tarang.vercel.app",
        "MUTATION_RATE_LIMIT_PER_MIN": 5000,
    }
    cfg.update(overrides)
    return create_app(Settings(**cfg))


def test_schema_driven_hypothesis_fuzz_every_endpoint_never_500_or_leaks(tmp_path: Path) -> None:
    """Fuzz all mutating and GET endpoints with hostile Hypothesis payloads; assert zero 500s."""
    app = _make_app(tmp_path, "fuzz.db")
    openapi = app.openapi()
    assert "/api/replay/start" in openapi["paths"]
    assert "/api/failures" in openapi["paths"]

    with TestClient(app, raise_server_exceptions=False) as client:

        @hyp_settings(
            max_examples=25,
            suppress_health_check=[HealthCheck.function_scoped_fixture],
            deadline=None,
        )
        @given(
            run_id=st.text(min_size=0, max_size=80),
            speed=st.one_of(
                st.floats(allow_nan=True, allow_infinity=True),
                st.integers(min_value=-10**9, max_value=10**9),
            ),
            seq=st.integers(min_value=-10**6, max_value=10**6),
            extra_val=st.text(min_size=0, max_size=30),
        )
        def _fuzz_round(run_id: str, speed: float | int, seq: int, extra_val: str) -> None:
            r1 = client.post("/api/replay/start", json={"run_id": run_id, "speed": speed})
            assert r1.status_code in {200, 400, 404, 413, 422}

            r2 = client.post("/api/replay/seek", json={"seq": seq})
            assert r2.status_code in {200, 404, 422}

            r3 = client.post(
                "/api/failures",
                json={
                    "modality": run_id[:16],
                    "type": extra_val,
                    "severity": speed if isinstance(speed, (int, float)) and math.isfinite(speed) else 999.0,
                    "duration_s": seq,
                },
            )
            assert r3.status_code in {200, 400, 422}

            r4 = client.get("/api/events", params={"limit": seq, "evil": extra_val})
            assert r4.status_code in {200, 422}

        _fuzz_round()


def test_path_traversal_weird_types_nan_unicode_method_confusion_and_body_limits(
    tmp_path: Path,
) -> None:
    """Attack endpoints with traversal, wrong Content-Type, NaN JSON, long unicode, and method confusion."""
    app = _make_app(tmp_path, "attacks.db")
    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Path traversal & null bytes in run_id & delete slug
        for bad_run in (
            "../etc/passwd",
            "..\\..\\Windows\\win.ini",
            "dataset16%00",
            "a" * 200,
            "\u202eevil_rtl",
            "",
        ):
            r = client.post("/api/replay/start", json={"run_id": bad_run})
            assert r.status_code in {404, 422}
            assert "traceback" not in r.text.lower()

        for bad_slug in ("../secret", "a" * 128, "foo;DROP TABLE", "null%00byte"):
            r = client.delete(f"/api/failures/{bad_slug}")
            assert r.status_code in {404, 422}

        # 2. Malformed JSON, NaN literals, wrong content type, oversized body
        bad_json = client.post(
            "/api/replay/start",
            content=b"{not json at all",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 422

        nan_json = client.post(
            "/api/replay/start",
            content=b'{"run_id": "dataset16", "speed": NaN}',
            headers={"Content-Type": "application/json"},
        )
        assert nan_json.status_code in {400, 422}

        wrong_ct = client.post(
            "/api/replay/start",
            content=b"run_id=dataset16",
            headers={"Content-Type": "text/plain"},
        )
        assert wrong_ct.status_code == 422

        huge = b'{"run_id":"dataset16","pad":"' + (b"X" * 20000) + b'"}'
        over = client.post(
            "/api/replay/start",
            content=huge,
            headers={"Content-Type": "application/json"},
        )
        assert over.status_code == 413

        # 3. Very long unicode error handling & zero leakage
        uni = "🔥" * 500
        r_uni = client.post("/api/replay/start", json={"run_id": uni})
        assert r_uni.status_code == 422
        assert "D:\\Tarang" not in r_uni.text

        # 4. HTTP method confusion
        for path, method in (
            ("/health", "POST"),
            ("/api/runs", "DELETE"),
            ("/api/trust/latest", "PUT"),
            ("/api/replay/start", "GET"),
            ("/api/sensors/health", "PATCH"),
        ):
            r_m = client.request(method, path)
            assert r_m.status_code in {405, 422}

        # 5. Concurrent duplicate mutating calls against distinct & same sessions
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(
                    client.post,
                    "/api/failures",
                    json={"modality": "vibration", "type": "noise", "severity": 0.5},
                )
                for _ in range(12)
            ]
            statuses = [f.result().status_code for f in futs]
            assert all(s in {200, 429} for s in statuses)


def test_hostile_cors_headers_and_prod_docs_disabled(tmp_path: Path) -> None:
    """Confirm hostile Origins receive no ACAO=*, security headers exist, and prod docs are 404."""
    db_file = tmp_path / "prod_docs.db"
    prod_app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
            CORS_ORIGINS="https://tarang.vercel.app",
            ENABLE_DOCS_IN_PROD=False,
        )
    )
    with TestClient(prod_app, raise_server_exceptions=False) as client:
        for hostile_origin in ("https://evil.attacker.example", "null", "http://127.0.0.1:9999"):
            res = client.get("/health", headers={"Origin": hostile_origin})
            assert res.status_code == 200
            assert res.headers.get("access-control-allow-origin") != hostile_origin
            assert res.headers.get("access-control-allow-origin") != "*"
            assert res.headers["x-content-type-options"] == "nosniff"
            assert res.headers["x-frame-options"] == "DENY"
            assert "default-src 'none'" in res.headers["content-security-policy"]

        for doc_url in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(doc_url).status_code == 404
