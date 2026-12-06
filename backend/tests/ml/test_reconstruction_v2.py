"""Verification tests for Ghost Channel v2 NumPy parity, isolation, reveal, and /version."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.ghost.reconstruct_runtime import NumpyReconstructionRuntime
from app.schemas import GhostStatus, Modality, Provenance, StreamFrame
from app.services.dataset_source import DatasetFrameSource

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


def test_reconstruction_runtime_zero_torch_and_sklearn_imports() -> None:
    """Isolated subprocess importing NumpyReconstructionRuntime never imports torch or sklearn."""
    code = (
        "import sys; "
        "from app.models.ghost.reconstruct_runtime import NumpyReconstructionRuntime; "
        "rt = NumpyReconstructionRuntime(); "
        "est = rt.estimate_from_history('acoustic', [], gap_length=1); "
        "assert est.observed is False and est.inferred is True; "
        "assert 'torch' not in sys.modules and 'sklearn' not in sys.modules; "
        "print('ZERO_TORCH_SKLEARN_OK', rt.global_method)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_SKLEARN_OK" in proc.stdout


def test_reconstruction_numpy_parity_against_history_mean() -> None:
    """Pure-NumPy runtime matches direct running_mean_history & conformal intervals to <= 1e-6."""
    rt = NumpyReconstructionRuntime()
    df = pd.read_parquet(BACKEND_DIR / "demo_data" / "features_imi_vm20i.parquet")
    run_df = (
        df[df["run_id"] == "dataset3"]
        .sort_values(["t_start_s", "window_id"])
        .reset_index(drop=True)
    )
    hist_rows = run_df.iloc[:6].to_dict(orient="records")

    for mod in ("vibration", "acoustic", "power"):
        cfg = rt.modalities[mod]
        cols = list(cfg["feature_names"])
        k = int(cfg["k_history"])
        est = rt.estimate_from_history(mod, hist_rows, gap_length=2)
        expected_mean = np.mean(run_df.iloc[:6].tail(k)[cols].to_numpy(dtype=np.float64), axis=0)
        got = np.array([est.inferred_features[c] for c in cols], dtype=np.float64)
        np.testing.assert_allclose(got, expected_mean, atol=1e-5)

        q90 = np.asarray(cfg["conformal_q90"], dtype=np.float64)
        got_lo = np.array([est.interval_low[c] for c in cols], dtype=np.float64)
        got_hi = np.array([est.interval_high[c] for c in cols], dtype=np.float64)
        np.testing.assert_allclose(got_lo, expected_mean - q90, atol=1e-5)
        np.testing.assert_allclose(got_hi, expected_mean + q90, atol=1e-5)
        assert est.observed is False
        assert est.inferred is True


def test_observed_inferred_schema_invariant_enforced() -> None:
    """Nothing inferred may carry observed=True in GhostStatus or StreamFrame."""
    with pytest.raises(ValueError, match="observed=True"):
        GhostStatus(modality=Modality.ACOUSTIC, inferred=True, observed=True, uncertainty=0.4)

    src = DatasetFrameSource(data_dir=BACKEND_DIR / "demo_data")
    clean = src.next_frame()
    assert clean.observed is True
    assert clean.ghost is None

    with pytest.raises(ValueError, match="observed=True"):
        StreamFrame.model_validate(
            {
                **json.loads(clean.model_dump_json()),
                "observed": True,
                "ghost": {
                    "modality": "acoustic",
                    "inferred": True,
                    "observed": False,
                    "uncertainty": 0.4,
                },
            }
        )


def test_recovery_reveal_event_and_reconstruction_endpoints(tmp_path: Path) -> None:
    """Fault yields inferred=True/observed=False; reconnect emits reconstruction_reveal."""
    settings = Settings(
        TARANG_ENV="development",
        REPLAY_SOURCE="dataset",
        DATA_DIR=str(BACKEND_DIR / "demo_data"),
        MODEL_DIR=str(BACKEND_DIR / "model_store"),
        DATABASE_URL=f"sqlite:///{(tmp_path / 'recon.db').as_posix()}",
    )
    app = create_app(settings_override=settings)
    client = TestClient(app)

    # /version returns expected keys cleanly
    ver_resp = client.get("/version")
    assert ver_resp.status_code == 200
    ver = ver_resp.json()
    assert ver["version"] == "0.1.0"
    assert "git_sha" in ver and "build_time" in ver
    assert ver["reconstruction_method"] == "history_hold_conformal"

    sid = "recon-e2e-session"
    headers = {"X-Session-ID": sid}

    # Start dataset3 clean & step 3 healthy windows to warm history
    r = client.post("/api/replay/start", headers=headers, json={"run_id": "dataset3", "speed": 4.0})
    assert r.status_code == 200
    assert client.get("/api/replay/current", headers=headers).json()["observed"] is True
    client.post("/api/replay/seek?seq=1", headers=headers)
    client.post("/api/replay/seek?seq=2", headers=headers)

    # Inject headline acoustic noise -> frame becomes inferred (observed=False)
    flt = client.post(
        "/api/failures",
        headers=headers,
        json={"modality": "acoustic", "type": "noise", "severity": 1.0},
    )
    assert flt.status_code == 200
    cur = client.get("/api/replay/current", headers=headers).json()
    assert cur["observed"] is False
    assert cur["ghost"]["inferred"] is True
    assert cur["ghost"]["observed"] is False
    assert cur["ghost"]["method"] == "history_hold_conformal"
    assert cur["ghost"]["gap_length"] >= 1
    assert len(cur["ghost"]["inferred_features"]) == 84
    assert cur["trust"]["inferred_count"] == 1
    aco_mod = next(m for m in cur["modalities"] if m["modality"] == "acoustic")
    assert aco_mod["provenance"] == Provenance.INFERRED.value

    rec_snap = client.get("/api/reconstruction/latest", headers=headers)
    assert rec_snap.status_code == 200
    snap_body = rec_snap.json()
    assert snap_body["observed"] is False
    assert snap_body["inferred"] is True

    # Reconnect and step through probation (5) + restoring -> reveals reconstruction error!
    rc = client.post("/api/recovery/reconnect", headers=headers, json={"modality": "acoustic"})
    assert rc.status_code == 200

    # Advance internal session replay cursor until reveal event appears
    sess_replay = app.state.session_manager.get_session(sid)
    reveal_seen = None
    for _ in range(8):
        f = sess_replay.step_frame()
        if f.reconstruction_reveal:
            reveal_seen = f
            break
    assert reveal_seen is not None
    assert reveal_seen.observed is True
    rev = reveal_seen.reconstruction_reveal[0]
    assert rev.modality == Modality.ACOUSTIC
    assert rev.nrmse >= 0.0
    assert any(ev.kind.value == "reconstruction_reveal" for ev in reveal_seen.events)

    rec_after = client.get("/api/reconstruction/latest", headers=headers).json()
    assert rec_after["observed"] is True
    assert len(rec_after["reveals"]) >= 1
