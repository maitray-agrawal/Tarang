"""API & WebSocket tests for DatasetFrameSource, injectable HealthProvider, and FaultService."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.repositories.models import EvidenceItemORM, PredictionORM, RunORM, SignalWindowORM
from app.schemas import (
    Availability,
    FailureType,
    FaultSpec,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
    Source,
    StreamFrame,
)
from app.sensor_intelligence.signal_dna import SignalDNAHealthProvider
from app.services.dataset_source import DatasetFrameSource
from app.services.faults import FaultService
from app.services.health import AvailabilityOnlyHealthProvider, HealthProvider


def _write_dataset_fixture_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    feat_rows: list[dict[str, Any]] = []
    sig_rows: list[dict[str, Any]] = []
    configs = [
        ("dataset16", "val", "normal", 4),
        ("dataset3", "val", "defective_tool", 3),
        ("dataset99_test", "test", "abnormal", 2),
    ]
    for rid, split_name, lbl, n_win in configs:
        for seq in range(n_win):
            wid = f"imi_vm20i__{rid}__w{seq:05d}"
            t0 = seq * 0.5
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
                    "tool": "T02",
                    "workpiece": "AA 6061",
                    "spindle_rpm": 6000.0,
                    "feed_mm_min": 720.0,
                    "natural_mtc_gap": bool(seq == 1),
                    "points_per_window": 32,
                    "vibration_json": json.dumps([round(0.1 * (i + seq), 4) for i in range(32)]),
                    "acoustic_json": json.dumps([round(45.0 + 0.2 * i, 4) for i in range(32)]),
                    "power_json": json.dumps([round(1800.0 + 5.0 * i, 4) for i in range(32)]),
                    "mtconnect_json": json.dumps([720.0] * 32),
                }
            )
    pd.DataFrame(feat_rows).to_parquet(base / "features_imi_vm20i.parquet", index=False)
    pd.DataFrame(sig_rows).to_parquet(base / "signal_store_imi_vm20i.parquet", index=False)
    return base


def test_dataset_replay_runs_controls_ordered_frames_and_db_rows(tmp_path: Path) -> None:
    data_dir = _write_dataset_fixture_dir(tmp_path / "processed")
    db_file = tmp_path / "dataset_api.db"
    application = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        )
    )

    with TestClient(application) as client:
        runs = client.get("/api/runs").json()
        run_ids = [r["run_id"] for r in runs]
        assert run_ids == ["dataset16", "dataset3"]
        assert "dataset99_test" not in run_ids
        assert all(r["synthetic_dev"] is False for r in runs)
        assert all(r["dataset_origin"] == "dataset" for r in runs)
        assert all("ground_truth_label" in r for r in runs)

        # Switch to dataset3 and test replay controls + seek
        start = client.post("/api/replay/start", json={"run_id": "dataset3", "speed": 2.0})
        assert start.status_code == 200
        assert start.json()["run_id"] == "dataset3"
        assert start.json()["seq"] == 0
        assert start.json()["data_origin"] == "replay"

        bad_start = client.post("/api/replay/start", json={"run_id": "nonexistent", "speed": 1.0})
        assert bad_start.status_code == 404

        assert client.post("/api/replay/pause").json()["paused"] is True
        assert client.post("/api/replay/resume").json()["paused"] is False
        seek = client.post("/api/replay/seek", json={"seq": 2})
        assert seek.status_code == 200
        assert seek.json()["seq"] == 2

        # Reset to 0 and verify WS emits ordered frames
        client.post("/api/replay/start", json={"run_id": "dataset16", "speed": 4.0})
        with client.websocket_connect("/ws/stream") as ws:
            frames = [StreamFrame.model_validate(ws.receive_json()) for _ in range(3)]
        seqs = [f.seq for f in frames]
        assert seqs == sorted(seqs)
        assert seqs[-1] > seqs[0]
        assert all(f.source == Source.REPLAY and f.data_origin == Source.REPLAY for f in frames)
        assert all(len(f.signals["vibration"]) == 32 for f in frames)
        assert all(len(f.signals["power"]) == 32 for f in frames)

        # Verify DB persistence rows
        with application.state.repository._session_factory() as session:
            db_runs = session.query(RunORM).all()
            db_wins = session.query(SignalWindowORM).all()
            db_preds = session.query(PredictionORM).all()
            db_evid = session.query(EvidenceItemORM).all()
            assert len(db_runs) == 2
            assert all(r.synthetic_dev is False for r in db_runs)
            assert len(db_wins) >= 3
            assert len(db_preds) >= 3
            assert len(db_evid) >= 12


class _StubHealthProvider(HealthProvider):
    def evaluate(
        self,
        *,
        window_meta: dict[str, Any] | None = None,
        features: dict[str, float] | None = None,
        active_faults: dict[Modality, FaultSpec] | None = None,
    ) -> list[ModalityStatus]:
        return [
            ModalityStatus(
                modality=Modality.VIBRATION,
                availability=Availability.DEGRADED,
                reliability=0.5,
                failure_type=FailureType.NOISE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.5,
            ),
            ModalityStatus(
                modality=Modality.ACOUSTIC,
                availability=Availability.OBSERVED,
                reliability=1.0,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.5,
            ),
            ModalityStatus(
                modality=Modality.POWER,
                availability=Availability.MISSING,
                reliability=0.0,
                failure_type=FailureType.DROPOUT,
                recovery_phase=RecoveryPhase.FAILED,
                provenance=Provenance.INFERRED,
                weight=0.0,
            ),
            ModalityStatus(
                modality=Modality.MTCONNECT,
                availability=Availability.OBSERVED,
                reliability=1.0,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.0,
            ),
        ]


def test_health_provider_injection_and_fault_service_hooks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data_dir = _write_dataset_fixture_dir(tmp_path / "processed")
    db_file = tmp_path / "health_fault.db"
    hook_calls: list[tuple[str, str, str]] = []

    def _injector_hook(
        payload: dict[str, Any], *, spec: FaultSpec, run_id: str, window_id: str
    ) -> dict[str, Any]:
        hook_calls.append((run_id, window_id, spec.type.value))
        out = dict(payload)
        out["power"] = [0.0] * 32
        return out

    with caplog.at_level(logging.INFO):
        fs = FaultService(injector_hook=_injector_hook)
        app_default = create_app(
            Settings(
                DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
                TARANG_ENV="test",
                REPLAY_SOURCE="dataset",
                DATA_DIR=str(data_dir),
            ),
            fault_service=fs,
        )
        assert "SignalDNAHealthProvider" in caplog.text
        assert isinstance(app_default.state.health_provider, SignalDNAHealthProvider)

    with TestClient(app_default) as client:
        # Register a power dropout fault -> HealthProvider drops power weight to 0.0
        post = client.post(
            "/api/failures",
            json={
                "modality": "power",
                "type": "dropout",
                "severity": 1.0,
                "start_s": 0.0,
                "duration_s": 10.0,
                "seed": 42,
            },
        )
        assert post.status_code == 200
        fault_id = post.json()["fault_id"]

        health = [
            ModalityStatus.model_validate(item)
            for item in client.get("/api/sensors/health").json()
        ]
        pwr = next(m for m in health if m.modality == Modality.POWER)
        assert pwr.availability == Availability.MISSING
        assert pwr.failure_type == FailureType.DROPOUT
        assert pwr.weight == 0.0

        # Advancing a frame invokes the FaultService injector hook
        client.post("/api/replay/seek", json={"seq": 1})
        assert len(hook_calls) >= 1

        # Deleting clears the fault; deleting unknown returns 404
        assert client.delete(f"/api/failures/{fault_id}").status_code == 200
        assert client.delete(f"/api/failures/{fault_id}").status_code == 404

    # Injectable custom HealthProvider
    app_stub = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'stub.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        ),
        health_provider=_StubHealthProvider(),
    )
    with TestClient(app_stub) as client:
        items = [ModalityStatus.model_validate(x) for x in client.get("/api/sensors/health").json()]
        vib = next(m for m in items if m.modality == Modality.VIBRATION)
        assert vib.failure_type == FailureType.NOISE
        assert vib.reliability == 0.5


    # Explicit fallback to AvailabilityOnlyHealthProvider (direct injection & missing MODEL_DIR)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        app_fallback = create_app(
            Settings(
                DATABASE_URL=f"sqlite:///{(tmp_path / 'fallback.db').as_posix()}",
                TARANG_ENV="test",
                REPLAY_SOURCE="dataset",
                DATA_DIR=str(data_dir),
                MODEL_DIR=str(tmp_path / "empty_model_store"),
            )
        )
    assert isinstance(app_fallback.state.health_provider, AvailabilityOnlyHealthProvider)
    assert "AvailabilityOnlyHealthProvider" in caplog.text
    with TestClient(app_fallback) as client:
        assert client.get("/health").json()["model_loaded"] is False

    app_explicit_avail = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'avail_exp.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(data_dir),
        ),
        health_provider=AvailabilityOnlyHealthProvider(),
    )
    with TestClient(app_explicit_avail) as client:
        assert client.get("/health").json()["model_loaded"] is False


def test_clean_clone_committed_demo_bundle_and_model_store_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backend starts from clean clone without data/ or artifacts/ via demo_data & model_store."""
    demo_dir = Path(__file__).resolve().parents[2] / "demo_data"
    model_dir = Path(__file__).resolve().parents[2] / "model_store"
    assert (demo_dir / "signal_store_imi_vm20i.parquet").exists()
    assert (demo_dir / "LICENSE_NOTICE.txt").exists()
    assert (model_dir / "signal_dna.joblib").exists()

    # Force default Settings resolution to use committed backend/demo_data without data/ dir
    import app.services.dataset_source as ds_mod

    monkeypatch.setattr(ds_mod, "REPO_ROOT", tmp_path / "clean_clone_without_data")

    db_file = tmp_path / "clean_clone.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="development",
        )
    )
    assert isinstance(app.state.replay_service._source, DatasetFrameSource)
    assert isinstance(app.state.health_provider, SignalDNAHealthProvider)
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        runs = client.get("/api/runs").json()
        assert {r["run_id"] for r in runs} == {"dataset16", "dataset17", "dataset3"}
        assert "dataset4" not in {r["run_id"] for r in runs}
        assert "dataset5" not in {r["run_id"] for r in runs}

        trust = client.get("/api/trust/latest").json()
        assert trust["abstained"] is True
        assert trust["model_version"] == "tarang-dataset-availability-only"

        with client.websocket_connect("/ws/stream") as ws:
            frame = StreamFrame.model_validate(ws.receive_json())
            assert frame.source == Source.REPLAY
            assert frame.trust.abstained is True
            assert frame.trust.model_version == "tarang-dataset-availability-only"
            assert len(frame.signals["vibration"]) == 32
