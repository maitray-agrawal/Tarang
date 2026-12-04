"""Regression tests for strict tracking-param allowance and timestamp-driven replay timing."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.schemas import StreamFrame


def _write_timing_dataset(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    feat_rows: list[dict[str, Any]] = []
    sig_rows: list[dict[str, Any]] = []

    runs = [
        ("run_regular", "val", "normal", [0.0, 0.5, 1.0, 1.5, 2.0]),
        ("run_irregular", "val", "abnormal", [0.0, 0.5, 4.0, 4.5]),
    ]
    for rid, split_name, lbl, starts in runs:
        for seq, t0 in enumerate(starts):
            wid = f"imi_vm20i__{rid}__w{seq:05d}"
            t1 = t0 + 1.0
            feat_rows.append(
                {
                    "window_id": wid,
                    "machine_config": "imi_vm20i",
                    "run_id": rid,
                    "split": split_name,
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "label": lbl,
                    "has_vibration": True,
                    "has_acoustic": True,
                    "has_power": True,
                    "has_mtconnect": True,
                }
            )
            sig_rows.append(
                {
                    "window_id": wid,
                    "machine_config": "imi_vm20i",
                    "run_id": rid,
                    "seq": seq,
                    "split": split_name,
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "label": lbl,
                    "tool": "T01",
                    "workpiece": "AA 6061",
                    "spindle_rpm": 6000.0,
                    "feed_mm_min": 720.0,
                    "natural_mtc_gap": False,
                    "points_per_window": 32,
                    "vibration_json": json.dumps([round(0.1 * (i + seq), 4) for i in range(32)]),
                    "acoustic_json": json.dumps([round(40.0 + 0.1 * i, 4) for i in range(32)]),
                    "power_json": json.dumps([round(1700.0 + 2.0 * i, 4) for i in range(32)]),
                    "mtconnect_json": json.dumps([720.0] * 32),
                }
            )
    pd.DataFrame(feat_rows).to_parquet(base / "features_imi_vm20i.parquet", index=False)
    pd.DataFrame(sig_rows).to_parquet(base / "signal_store_imi_vm20i.parquet", index=False)
    return base


def test_tracking_query_params_allowed_on_get_only_and_strict_elsewhere(tmp_path: Path) -> None:
    data_dir = _write_timing_dataset(tmp_path / "processed")
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'q.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        )
    )

    with TestClient(app) as client:
        for path in ("/health", "/api/machines", "/api/runs"):
            clean = client.get(path)
            assert clean.status_code == 200
            tracked = client.get(f"{path}?utm_source=chatgpt.com&utm_medium=referral&gclid=xyz")
            assert tracked.status_code == 200
            assert tracked.json() == clean.json()

        # Non-GET tracking param still strictly rejected on mutating endpoints
        for bad_url in (
            "/health?evil=1",
            "/api/machines?foo=bar",
            "/api/runs?utm_source=chatgpt.com&extra_param=1",
            f"/health?utm_source={'a' * 300}",
            "/health?utm_source=bad%00val",
        ):
            res = client.get(bad_url)
            assert res.status_code == 422

        mutating_res = client.post("/api/replay/pause?utm_source=chatgpt.com")
        assert mutating_res.status_code == 422


def test_timestamp_driven_intervals_irregular_gaps_speed_loop_and_atomic_seek(
    tmp_path: Path,
) -> None:
    data_dir = _write_timing_dataset(tmp_path / "processed")
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 't.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        )
    )

    with TestClient(app) as client:
        headers = {"X-Session-Id": "timing-audit-session"}

        # Irregular gap metadata and proportional interval scaling
        start_irr = client.post(
            "/api/replay/start",
            json={"run_id": "run_irregular", "speed": 1.0, "loop": False},
            headers=headers,
        )
        assert start_irr.status_code == 200
        assert start_irr.json()["seq"] == 0
        f0 = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        assert f0.seq == 0
        assert f0.source_t_start_s == 0.0
        assert f0.source_t_end_s == 1.0
        assert f0.next_hop_s == 0.5
        assert f0.replay_speed == 1.0
        assert f0.replay_loop is False

        # Seek to seq=1 (which precedes the 0.5 -> 4.0s gap, delta = 3.5s)
        seek1 = client.post("/api/replay/seek", json={"seq": 1}, headers=headers)
        assert seek1.status_code == 200
        assert seek1.json()["seq"] == 1
        f1 = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        assert f1.seq == 1
        assert f1.source_t_start_s == 0.5
        assert f1.next_hop_s == 3.5

        # Changing speed must scale interval WITHOUT resetting seq back to 0
        spd2 = client.post("/api/replay/speed", json={"speed": 2.0}, headers=headers)
        assert spd2.status_code == 200
        assert spd2.json()["seq"] == 1
        assert spd2.json()["interval_seconds"] == 1.75

        spd4 = client.post("/api/replay/speed", json={"speed": 4.0}, headers=headers)
        assert spd4.status_code == 200
        assert spd4.json()["seq"] == 1
        assert spd4.json()["interval_seconds"] == 0.875

        # Atomic seek at seq=2 keeps current frame, health, trust, and weights synchronized
        seek2 = client.post("/api/replay/seek", json={"seq": 2}, headers=headers)
        assert seek2.status_code == 200
        assert seek2.json()["seq"] == 2
        f2 = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        assert f2.seq == 2
        assert f2.source_t_start_s == 4.0
        assert f2.next_hop_s == 0.5

        cur = StreamFrame.model_validate(client.get("/api/replay/current", headers=headers).json())
        health = client.get("/api/sensors/health", headers=headers).json()
        trust = client.get("/api/trust/latest", headers=headers).json()
        weights = client.get("/api/fusion/weights", headers=headers).json()
        assert cur.seq == 2
        assert cur.window_id == f2.window_id
        assert trust == cur.trust.model_dump(mode="json")
        assert health == [m.model_dump(mode="json") for m in cur.modalities]
        assert weights["weights"] == {m.modality.value: m.weight for m in cur.modalities}
        assert weights["history"][-1]["seq"] == 2
        assert weights["history"][-1]["ts"] == cur.ts.isoformat()

        # Loop OFF stops cleanly at final frame instead of wrapping to 0
        seek_end = client.post("/api/replay/seek", json={"seq": 3}, headers=headers)
        assert seek_end.status_code == 200
        end_frame = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        assert end_frame.seq == 3
        assert end_frame.next_hop_s is None

        replay = app.state.session_manager.get_session("timing-audit-session")
        assert end_frame.replay_paused is False
        replay.step_frame()
        after_end = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        assert after_end.seq == 3
        assert after_end.replay_paused is True

        # Loop ON wraps cleanly back to frame 0
        loop_on = client.post("/api/replay/loop", json={"loop": True}, headers=headers)
        assert loop_on.status_code == 200
        assert loop_on.json()["loop"] is True
        client.post("/api/replay/resume", headers=headers)
        wrapped = replay.step_frame()
        assert wrapped.seq == 0

        # Restart returns to seq 0 and resets speed/pause cleanly
        restart_res = client.post(
            "/api/replay/start",
            json={"run_id": "run_regular", "speed": 1.0, "loop": True},
            headers=headers,
        )
        assert restart_res.status_code == 200
        restarted = StreamFrame.model_validate(
            client.get("/api/replay/current", headers=headers).json()
        )
        assert restarted.seq == 0
        assert restarted.next_hop_s == 0.5
        assert app.state.session_manager.get_session("timing-audit-session").interval_seconds == 0.5


def test_ws_stream_real_frame_intervals_scale_with_speed_and_do_not_reset(
    tmp_path: Path,
) -> None:
    data_dir = _write_timing_dataset(tmp_path / "processed")
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'ws_t.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        )
    )

    with TestClient(app) as client:
        headers = {"X-Session-Id": "ws-timing-session"}
        client.post(
            "/api/replay/start",
            json={"run_id": "run_regular", "speed": 1.0, "loop": True},
            headers=headers,
        )

        # Measure real inter-frame WS deltas at 1x (expected ~500ms for 0.5s hop)
        timestamps_1x: list[float] = []
        seqs_1x: list[int] = []
        with client.websocket_connect("/ws/stream?session_id=ws-timing-session") as ws:
            for _ in range(3):
                frame = StreamFrame.model_validate(ws.receive_json())
                timestamps_1x.append(time.monotonic())
                seqs_1x.append(frame.seq)

        deltas_1x = [timestamps_1x[i + 1] - timestamps_1x[i] for i in range(len(timestamps_1x) - 1)]
        assert seqs_1x == [0, 1, 2]
        assert all(0.42 <= d <= 0.65 for d in deltas_1x), f"Unexpected 1x deltas: {deltas_1x}"

        # Change to 2x (expected ~250ms for 0.5s hop) without resetting to 0
        spd2 = client.post("/api/replay/speed", json={"speed": 2.0}, headers=headers)
        assert spd2.status_code == 200
        assert spd2.json()["seq"] == 2
        assert spd2.json()["interval_seconds"] == 0.25

        timestamps_2x: list[float] = []
        seqs_2x: list[int] = []
        with client.websocket_connect("/ws/stream?session_id=ws-timing-session") as ws:
            for _ in range(3):
                frame = StreamFrame.model_validate(ws.receive_json())
                timestamps_2x.append(time.monotonic())
                seqs_2x.append(frame.seq)

        deltas_2x = [timestamps_2x[i + 1] - timestamps_2x[i] for i in range(len(timestamps_2x) - 1)]
        assert seqs_2x == [2, 3, 4]
        assert all(0.18 <= d <= 0.42 for d in deltas_2x), f"Unexpected 2x deltas: {deltas_2x}"

        # Change to 4x (expected ~125ms for 0.5s hop) without resetting to 0
        spd4 = client.post("/api/replay/speed", json={"speed": 4.0}, headers=headers)
        assert spd4.status_code == 200
        assert spd4.json()["seq"] == 4
        assert spd4.json()["interval_seconds"] == 0.125

        timestamps_4x: list[float] = []
        seqs_4x: list[int] = []
        with client.websocket_connect("/ws/stream?session_id=ws-timing-session") as ws:
            for _ in range(3):
                frame = StreamFrame.model_validate(ws.receive_json())
                timestamps_4x.append(time.monotonic())
                seqs_4x.append(frame.seq)

        deltas_4x = [timestamps_4x[i + 1] - timestamps_4x[i] for i in range(len(timestamps_4x) - 1)]
        assert seqs_4x[0] == 4
        assert all(0.08 <= d <= 0.25 for d in deltas_4x), f"Unexpected 4x deltas: {deltas_4x}"
        assert sum(deltas_4x) < sum(deltas_2x) < sum(deltas_1x)
        avg_1x = sum(deltas_1x) / len(deltas_1x)
        avg_2x = sum(deltas_2x) / len(deltas_2x)
        avg_4x = sum(deltas_4x) / len(deltas_4x)
        print(
            f"MEASURED_WS_TIMING "
            f"1x={avg_1x*1000:.1f}ms ({1.0/avg_1x:.2f} FPS) "
            f"2x={avg_2x*1000:.1f}ms ({1.0/avg_2x:.2f} FPS) "
            f"4x={avg_4x*1000:.1f}ms ({1.0/avg_4x:.2f} FPS)"
        )
