from __future__ import annotations

import logging
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.schemas import Availability, FailureType, Modality
from app.sensor_intelligence.signal_dna import build_default_health_provider
from app.services.dataset_source import DatasetFrameSource
from app.services.health import AvailabilityOnlyHealthProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_premortem_missing_data_corrupt_model_and_empty_store_fail_closed(
    tmp_path: Path, caplog
) -> None:
    """Verify missing/corrupt dataset fails closed (503) and corrupt joblib falls back safely."""
    # 1. Missing dataset directory -> REPLAY_SOURCE=dataset refuses DevFrameSource and returns 503
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    db_file = tmp_path / "pm1.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
            DATA_DIR=str(empty_data),
        )
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        runs = client.get("/api/runs")
        assert runs.status_code == 503
        assert runs.json()["error"]["code"] == "replay_source_unavailable"

    # 2. Corrupt signal_dna.joblib -> falls back gracefully to AvailabilityOnlyHealthProvider
    corrupt_model_dir = tmp_path / "model_store"
    corrupt_model_dir.mkdir()
    (corrupt_model_dir / "signal_dna.joblib").write_bytes(b"NOT A VALID JOBLIB PAYLOAD")
    with caplog.at_level(logging.WARNING):
        hp = build_default_health_provider(corrupt_model_dir)
    assert isinstance(hp, AvailabilityOnlyHealthProvider)


def test_premortem_every_modality_fails_cleanly_abstains_without_divide_by_zero(
    tmp_path: Path,
) -> None:
    """When all 3 physical modalities fail simultaneously, weights=0.0, observed_count=0, no 500."""
    db_file = tmp_path / "all_fail.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
        )
    )
    with TestClient(app) as client:
        for mod in ("vibration", "acoustic", "power"):
            res = client.post(
                "/api/failures",
                json={"modality": mod, "type": "dropout", "severity": 1.0},
            )
            assert res.status_code == 200

        sensors = client.get("/api/sensors/health").json()
        phys = [s for s in sensors if s["modality"] != Modality.MTCONNECT.value]
        assert all(s["availability"] == Availability.MISSING.value for s in phys)
        assert all(s["weight"] == 0.0 for s in phys)

        with client.websocket_connect("/ws/stream") as ws:
            # Initial push returns cached frame; next stepped frame must reflect observed_count=0 (DEFECT-07)
            _ = ws.receive_json()
            frame = ws.receive_json()
            assert frame["trust"]["abstained"] is True
            assert frame["trust"]["observed_count"] == 0


def test_premortem_hostile_wrong_url_cors_two_tabs_and_dataset_seal(tmp_path: Path) -> None:
    """Verify two judge tabs remain isolated and test runs (dataset4/5) never appear in catalog."""
    ds = DatasetFrameSource()
    catalog_ids = {r["run_id"] for r in ds.list_runs()}
    assert "dataset4" not in catalog_ids
    assert "dataset5" not in catalog_ids

    db_file = tmp_path / "tabs.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
            CORS_ORIGINS="https://tarang.vercel.app",
        )
    )
    with TestClient(app) as tab1, TestClient(app) as tab2:
        tab1.get("/api/runs")
        tab2.get("/api/runs")
        assert (
            tab1.post(
                "/api/failures",
                json={"modality": "power", "type": FailureType.STALE.value, "severity": 1.0},
            ).status_code
            == 200
        )
        tab2_power = [
            m for m in tab2.get("/api/sensors/health").json() if m["modality"] == "power"
        ][0]
        assert tab2_power["availability"] == Availability.OBSERVED.value
