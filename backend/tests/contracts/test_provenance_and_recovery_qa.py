from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.schemas import RecoveryPhase, RecoveryStatusItem, Source, TrustEnvelope

REPO_ROOT = Path(__file__).resolve().parents[3]
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"


def _read_frontend(rel_path: str) -> str:
    return (FRONTEND_SRC / rel_path).read_text(encoding="utf-8")


def test_synthetic_dev_provenance_across_backend_and_frontend(tmp_path: Path) -> None:
    """Check synthetic_dev markers, replay-only origin, and no live/fabricated claims."""
    db_file = tmp_path / "prov.db"
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="dev",
            REPLAY_SOURCE="dev",
        )
    )
    with TestClient(app) as client:
        runs = client.get("/api/runs").json()
        assert all(r["synthetic_dev"] is True for r in runs)
        assert all(r["data_origin"] == "replay" for r in runs)

        trust = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert trust.data_origin == Source.REPLAY
        assert "synthetic_dev" in trust.model_version

    fixtures = _read_frontend("fixtures/syntheticDev.ts")
    assert "source: 'replay'" in fixtures
    assert "data_origin: 'replay'" in fixtures
    assert "synthetic_dev" in fixtures
    assert "source: 'live'" not in fixtures

    layout = _read_frontend("components/Layout.tsx")
    assert "SYNTHETIC_DEV FIXTURE" in layout
    assert "isLiveTelemetry ? 'LIVE' : 'REPLAY'" in layout

    command_center = _read_frontend("pages/CommandCenter.tsx")
    assert "live/replay" not in command_center.lower()

    sensor_health = _read_frontend("components/command/SensorHealthList.tsx")
    assert "live physical telemetry" not in sensor_health.lower()

    bench = _read_frontend("pages/ResearchBench.tsx")
    cal_panel = _read_frontend("components/bench/CalibrationReliabilityPanel.tsx")
    assert "getExperiments()" in bench
    assert "never fabricated" in cal_panel.lower()


def test_trust_drawer_evidence_handling_and_scroll_invariants() -> None:
    """Verify TrustDrawer enforces separation of metrics, evidence distinction, and scrolling."""
    drawer = _read_frontend("components/TrustDrawer.tsx")
    assert "overflow-y-auto" in drawer
    assert "Calibrated Confidence" in drawer
    assert "Ensemble Uncertainty" in drawer
    assert "Independent metrics (do not sum to 100%)" in drawer
    assert "Observed" in drawer
    assert "Inferred (Ghost Channel)" in drawer
    assert "Context (Not a physical sensor)" in drawer
    assert "abstain_reason" in drawer


def test_backend_driven_recovery_states_and_mtconnect_exclusion() -> None:
    """Verify RecoveryPhase contract, stepper/command integration, and MTConnect exclusion."""
    expected_phases = {p.value for p in RecoveryPhase}
    assert expected_phases == {"healthy", "failed", "probation", "restoring"}

    rec = RecoveryStatusItem.model_validate(
        {"modality": "vibration", "recovery_phase": "restoring", "ghost_error": 0.041}
    )
    assert rec.recovery_phase == RecoveryPhase.RESTORING
    assert rec.ghost_error == 0.041

    stepper = _read_frontend("components/failure/RecoveryHandshakeStepper.tsx")
    for phase in ("failed", "probation", "restoring", "healthy"):
        assert phase in stepper
    assert "ghost_error" in stepper

    cc = _read_frontend("pages/CommandCenter.tsx")
    assert "triggerReconnect" in cc
    assert "recoveryStatus" in cc

    meta = _read_frontend("utils/modalityMeta.ts")
    builder = _read_frontend("components/failure/FaultInjectionBuilder.tsx")
    assert "PHYSICAL_MODALITIES" in builder
    assert "'vibration',\n  'acoustic',\n  'power'," in meta
    expected_caption = (
        "MTConnect provides contextual machine metadata, not a physical sensor signal."
    )
    assert expected_caption in builder
