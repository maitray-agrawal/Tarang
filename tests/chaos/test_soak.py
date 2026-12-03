from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import psutil
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
SOAK_LOG_PATH = REPO_ROOT / "artifacts" / "logs" / "soak_report.json"


def run_soak(duration_s: float, db_dir: Path | None = None) -> dict[str, object]:
    """Run replay loop with repeated fault inject/clear cycles, logging RAM, CPU, & latency."""
    tmp_ctx = tempfile.TemporaryDirectory() if db_dir is None else None
    work_dir = db_dir if db_dir is not None else Path(tmp_ctx.name)
    db_file = work_dir / "soak.db"

    try:
        app = create_app(
            Settings(
                DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
                TARANG_ENV="test",
                REPLAY_SOURCE="dataset",
                MUTATION_RATE_LIMIT_PER_MIN=100000,
                MAX_DB_ROWS_PER_SESSION=100,
            )
        )
        proc = psutil.Process()
        proc.cpu_percent(interval=None)

        samples: list[dict[str, float]] = []
        latencies_ms: list[float] = []
        iterations = 0
        t_start = time.perf_counter()
        next_sample_at = t_start

        with TestClient(app) as client:
            runs = client.get("/api/runs").json()
            run_ids = [r["run_id"] for r in runs]
            active_fault_id: str | None = None

            with client.websocket_connect("/ws/stream") as ws:
                _ = ws.receive_json()

                while (time.perf_counter() - t_start) < duration_s:
                    t0 = time.perf_counter()

                    if iterations % 20 == 0 and run_ids:
                        rid = run_ids[(iterations // 20) % len(run_ids)]
                        r_start = client.post(
                            "/api/replay/start", json={"run_id": rid, "speed": 4.0}
                        )
                        assert r_start.status_code == 200

                    if iterations % 7 == 0:
                        mod = ("vibration", "acoustic", "power")[(iterations // 7) % 3]
                        r_flt = client.post(
                            "/api/failures",
                            json={"modality": mod, "type": "dropout", "severity": 1.0},
                        )
                        assert r_flt.status_code == 200
                        active_fault_id = r_flt.json()["fault_id"]
                    elif iterations % 7 == 4 and active_fault_id is not None:
                        r_del = client.delete(f"/api/failures/{active_fault_id}")
                        assert r_del.status_code == 200
                        active_fault_id = None

                    if iterations % 11 == 0:
                        r_seek = client.post("/api/replay/seek", json={"seq": iterations % 15})
                        assert r_seek.status_code == 200

                    frame = ws.receive_json()
                    assert "trust" in frame

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    iterations += 1

                    now = time.perf_counter()
                    if now >= next_sample_at or iterations == 1:
                        samples.append(
                            {
                                "elapsed_s": round(now - t_start, 2),
                                "iterations": float(iterations),
                                "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                                "cpu_pct": round(proc.cpu_percent(interval=None), 2),
                                "last_latency_ms": round(elapsed_ms, 2),
                            }
                        )
                        next_sample_at = now + max(0.5, duration_s / 10.0)

        rss_series = [s["rss_mb"] for s in samples]
        warmup_rss = rss_series[1] if len(rss_series) > 2 else rss_series[0]
        end_rss = rss_series[-1]
        rss_growth_mb = round(end_rss - warmup_rss, 2)
        lat_sorted = sorted(latencies_ms)
        p95_ms = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]

        report: dict[str, object] = {
            "duration_s": round(time.perf_counter() - t_start, 2),
            "target_duration_s": duration_s,
            "iterations": iterations,
            "samples": samples,
            "rss_start_mb": rss_series[0],
            "rss_warmup_mb": warmup_rss,
            "rss_end_mb": end_rss,
            "rss_growth_after_warmup_mb": rss_growth_mb,
            "p95_iteration_ms": round(p95_ms, 2),
        }
        SOAK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        SOAK_LOG_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def test_soak_replay_and_fault_cycles_no_memory_leak(tmp_path: Path) -> None:
    """Run replay + fault soak loop (TARANG_SOAK_SECONDS env, default 5s; supports 1800s)."""
    duration_s = float(os.environ.get("TARANG_SOAK_SECONDS", "5.0"))
    report = run_soak(duration_s=duration_s, db_dir=tmp_path)
    assert int(report["iterations"]) >= 5
    # After initial warmup allocation, RSS growth must stay bounded (< 25 MB)
    assert float(report["rss_growth_after_warmup_mb"]) < 25.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TARANG replay & fault soak runner")
    parser.add_argument("--seconds", type=float, default=1800.0, help="Soak duration seconds")
    args = parser.parse_args()
    out = run_soak(args.seconds)
    print(json.dumps(out, indent=2))
