"""D4-BACKEND-CORE verification: inference, fault bank, recovery, experiments, defects."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.schemas import (
    Availability,
    ExperimentResult,
    FailureType,
    FaultSpec,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
    StreamFrame,
    TrustEnvelope,
)
from app.services.dataset_source import DatasetFrameSource
from app.services.faults import FAULT_PRESET_MAP, FaultService
from app.services.inference import InferenceService
from app.services.recovery import RecoveryStatusEntry

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
DRY_RUN_BUNDLE = REPO_ROOT / "artifacts" / "promote_dry_run" / "v0.1.0"


def _make_bundle_store(tmp_path: Path, *, use_pointer_txt: bool = True) -> Path:
    """Create a MODEL_DIR containing a real pure-NumPy bundle (and experiments)."""
    store = tmp_path / "model_store"
    store.mkdir(parents=True, exist_ok=True)
    target_name = "v0.1.0" if use_pointer_txt else "current"
    shutil.copytree(DRY_RUN_BUNDLE, store / target_name)
    if use_pointer_txt:
        (store / "current.txt").write_text("v0.1.0\n", encoding="utf-8")
    shutil.copyfile(
        BACKEND_DIR / "model_store" / "signal_dna.joblib",
        store / "signal_dna.joblib",
    )
    shutil.copytree(BACKEND_DIR / "model_store" / "experiments", store / "experiments")
    return store


def test_numpy_inference_weights_abstention_and_fallback(tmp_path: Path) -> None:
    """Verify pure-NumPy ensemble weights=1, abstain on 2 failures, and fallback."""
    if not DRY_RUN_BUNDLE.exists():
        pytest.skip("Dry-run NumPy bundle not generated yet.")

    # 1. Missing current bundle -> clean availability-only fallback
    fallback_inf = InferenceService.from_model_dir(tmp_path / "no_model")
    assert fallback_inf.model_loaded is False
    assert fallback_inf.model_version == InferenceService.FALLBACK_MODEL_VERSION

    # 2. Loaded from current.txt + current/
    store_ptr = _make_bundle_store(tmp_path, use_pointer_txt=True)
    inf_ptr = InferenceService.from_model_dir(store_ptr)
    assert inf_ptr.model_loaded is True
    assert inf_ptr.model_version == "tarang-v0.1.0"

    store_dir = _make_bundle_store(tmp_path / "direct", use_pointer_txt=False)
    inf = InferenceService.from_model_dir(store_dir)
    assert inf.model_loaded is True

    demo_feat_df = pd.read_parquet(BACKEND_DIR / "demo_data" / "features_imi_vm20i.parquet")
    sample_row = demo_feat_df[demo_feat_df["run_id"] == "dataset16"].iloc[0].to_dict()

    def _status(
        mod: Modality,
        *,
        rel: float = 0.98,
        avail: Availability = Availability.OBSERVED,
        phase: RecoveryPhase = RecoveryPhase.HEALTHY,
        ft: FailureType = FailureType.NONE,
    ) -> ModalityStatus:
        return ModalityStatus(
            modality=mod,
            availability=avail,
            reliability=rel,
            failure_type=ft,
            recovery_phase=phase,
            provenance=Provenance.OBSERVED,
            weight=0.0,
        )

    # Normal 3-modality prediction
    healthy_mods = [
        _status(Modality.VIBRATION),
        _status(Modality.ACOUSTIC),
        _status(Modality.POWER),
        _status(Modality.MTCONNECT),
    ]
    res_ok = inf.infer_window(features=sample_row, modalities=healthy_mods)
    assert res_ok.latency_ms >= 0.0
    assert res_ok.trust.abstained is False
    phys_sum = sum(m.weight for m in res_ok.modalities if m.modality != Modality.MTCONNECT)
    assert phys_sum == pytest.approx(1.0, abs=1e-5)
    assert next(m for m in res_ok.modalities if m.modality == Modality.MTCONNECT).weight == 0.0

    # Single failed modality (headline: acoustic noise/failed -> weight == 0.0, still predicts)
    one_failed = [
        _status(Modality.VIBRATION),
        _status(
            Modality.ACOUSTIC,
            rel=0.0,
            avail=Availability.MISSING,
            phase=RecoveryPhase.FAILED,
            ft=FailureType.NOISE,
        ),
        _status(Modality.POWER),
        _status(Modality.MTCONNECT),
    ]
    res_one = inf.infer_window(
        features=sample_row,
        modalities=one_failed,
        recovery_multipliers={Modality.VIBRATION: 1.0, Modality.ACOUSTIC: 0.0, Modality.POWER: 1.0},
    )
    aco_w = next(m for m in res_one.modalities if m.modality == Modality.ACOUSTIC).weight
    assert aco_w == 0.0
    assert res_one.trust.abstained is False
    assert (
        sum(m.weight for m in res_one.modalities if m.modality != Modality.MTCONNECT)
        == pytest.approx(1.0, abs=1e-5)
    )

    # Two faulted modalities -> must abstain with 'failed sensor' reason
    two_failed = [
        _status(
            Modality.VIBRATION,
            rel=0.0,
            avail=Availability.MISSING,
            phase=RecoveryPhase.FAILED,
            ft=FailureType.DROPOUT,
        ),
        _status(
            Modality.ACOUSTIC,
            rel=0.0,
            avail=Availability.MISSING,
            phase=RecoveryPhase.FAILED,
            ft=FailureType.NOISE,
        ),
        _status(Modality.POWER),
        _status(Modality.MTCONNECT),
    ]
    res_two = inf.infer_window(
        features=sample_row,
        modalities=two_failed,
        recovery_multipliers={Modality.VIBRATION: 0.0, Modality.ACOUSTIC: 0.0, Modality.POWER: 1.0},
    )
    assert res_two.trust.abstained is True
    assert res_two.trust.abstain_reason is not None
    assert "failed sensor" in res_two.trust.abstain_reason.lower()

    # Verify low-confidence & OOD abstention reasons when adopted_rules enable them
    cfg = json.loads((store_dir / "current" / "config.json").read_text(encoding="utf-8"))
    cfg["adopted_rules"] = ["sensor_health", "confidence", "mahalanobis_ood"]
    cfg["thresholds"]["confidence_tau_for_target_cov"] = 0.9999
    cfg["thresholds"]["mahalanobis_ood_max_for_target_cov"] = 0.0001
    (store_dir / "current" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    strict_inf = InferenceService.from_model_dir(store_dir)
    res_strict = strict_inf.infer_window(features=sample_row, modalities=healthy_mods)
    assert res_strict.trust.abstained is True
    assert res_strict.trust.abstain_reason is not None
    assert "low confidence" in res_strict.trust.abstain_reason
    assert "out of distribution" in res_strict.trust.abstain_reason


def test_fault_bank_presets_all_demo_runs_and_reject_non_preset_422(tmp_path: Path) -> None:
    """Verify all 8 presets across dataset16/dataset17/dataset3 and HTTP 422 on non-presets."""
    bank_df = pd.read_parquet(BACKEND_DIR / "demo_data" / "fault_bank.parquet")
    ds = DatasetFrameSource(
        data_dir=BACKEND_DIR / "demo_data",
        fault_service=FaultService(),
    )
    for run_id in ("dataset16", "dataset17", "dataset3"):
        ds.select_run(run_id)
        frame = ds.reset()
        wid = frame.window_id
        for (mod, ftype), preset in FAULT_PRESET_MAP.items():
            for sev in (0.5, 1.0):
                svc = FaultService()
                fid = svc.register_fault(
                    FaultSpec(modality=mod, type=ftype, severity=sev, start_s=0.0),
                    run_id=run_id,
                    require_preset=True,
                    window_id=wid,
                )
                expected = bank_df[
                    (bank_df["preset"] == preset)
                    & (bank_df["severity"] == sev)
                    & (bank_df["window_id"] == wid)
                ].iloc[0]
                out = svc.apply_to_window_payload(
                    run_id=run_id,
                    window_id=wid,
                    t_start_s=0.0,
                    t_end_s=1.0,
                    payload={"features": {}, "meta": {}},
                )
                assert out[mod.value] == json.loads(str(expected[f"{mod.value}_json"]))
                pref = {"vibration": "vib", "acoustic": "aco", "power": "pwr"}[mod.value]
                assert out["sdna"][mod.value]["reliability"] == pytest.approx(
                    float(expected[f"sdna_{pref}_reliability"])
                )
                assert svc.clear_fault(fid) is True

    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'preset422.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
        )
    )
    with TestClient(app) as client:
        for mod, bad_type in (
            ("vibration", "noise"),
            ("acoustic", "flatline"),
            ("power", "saturation"),
            ("mtconnect", "dropout"),
        ):
            r = client.post(
                "/api/failures",
                json={"modality": mod, "type": bad_type, "severity": 1.0},
            )
            assert r.status_code == 422, f"Expected 422 for {(mod, bad_type)}, got {r.status_code}"


def test_headline_acoustic_noise_abstention_recovery_and_experiments(tmp_path: Path) -> None:
    """Exercise full storyline: acoustic noise (weight=0) -> 2nd fault -> recovery -> HEALTHY."""
    if not DRY_RUN_BUNDLE.exists():
        pytest.skip("Dry-run NumPy bundle not generated yet.")

    store = _make_bundle_store(tmp_path, use_pointer_txt=True)
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'story.db').as_posix()}",
            TARANG_ENV="test",
            REPLAY_SOURCE="dataset",
            MODEL_DIR=str(store),
        )
    )
    with TestClient(app) as client:
        # Seek to baseline window seq=1 (all 3 sensors high-reliability) before fault injection
        assert client.post("/api/replay/seek", json={"seq": 1}).status_code == 200
        # Clean state predicts with real fusion model
        w0 = client.get("/api/fusion/weights").json()
        assert sum(w0["weights"][m] for m in ("vibration", "acoustic", "power")) == pytest.approx(
            1.0, abs=1e-5
        )
        assert w0["weights"]["mtconnect"] == 0.0
        assert len(w0["history"]) >= 1
        t0 = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert t0.model_version == "tarang-v0.1.0"
        assert t0.abstained is False

        # Step 1: Inject ACOUSTIC NOISE fault -> acoustic weight drops to 0.0 (DEFECT-07)
        r_aco = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
        )
        assert r_aco.status_code == 200
        sensors_after_aco = {s["modality"]: s for s in client.get("/api/sensors/health").json()}
        assert sensors_after_aco["acoustic"]["recovery_phase"] == "failed"
        assert sensors_after_aco["acoustic"]["weight"] == 0.0
        assert (
            sensors_after_aco["vibration"]["weight"] + sensors_after_aco["power"]["weight"]
            == pytest.approx(1.0, abs=1e-5)
        )
        t_after_aco = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert t_after_aco.abstained is False

        # Step 2: Inject 2nd fault (drop_vibration) -> triggers abstention with failed sensor reason
        r_vib = client.post(
            "/api/failures",
            json={"modality": "vibration", "type": "dropout", "severity": 1.0},
        )
        assert r_vib.status_code == 200
        t_abstain = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert t_abstain.abstained is True
        assert t_abstain.abstain_reason is not None
        assert "failed sensor" in t_abstain.abstain_reason.lower()

        # Clear 2nd fault via DELETE and verify immediate recovery of vibration (DEFECT-07)
        assert client.delete(f"/api/failures/{r_vib.json()['fault_id']}").status_code == 200
        t_resumed = TrustEnvelope.model_validate(client.get("/api/trust/latest").json())
        assert t_resumed.abstained is False

        # Step 3: Reconnect acoustic -> PROBATION -> RESTORING -> HEALTHY with latency
        bad_rec = client.post("/api/recovery/reconnect", json={"modality": "mtconnect"})
        assert bad_rec.status_code == 422
        rec_start = client.post("/api/recovery/reconnect", json={"modality": "acoustic"})
        assert rec_start.status_code == 200
        assert rec_start.json() == {"modality": "acoustic", "recovery_phase": "probation"}

        seen_phases: list[str] = []
        # Step through clean windows avoiding seq=3 natural power dip: seq=2,4,5,6...
        for seq in (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
            seek = client.post("/api/replay/seek", json={"seq": seq})
            assert seek.status_code == 200
            status_list = [
                RecoveryStatusEntry.model_validate(item)
                for item in client.get("/api/recovery/status").json()
            ]
            aco_item = next(s for s in status_list if s.modality == Modality.ACOUSTIC)
            seen_phases.append(aco_item.recovery_phase.value)
            if aco_item.recovery_phase == RecoveryPhase.HEALTHY:
                assert aco_item.latency_ms is not None and aco_item.latency_ms >= 0.0
                break

        assert "probation" in seen_phases
        assert "restoring" in seen_phases
        assert seen_phases[-1] == "healthy"

        # Step 4: Verify /api/experiments & /api/experiments/{id} match JSON files
        exp_list = client.get("/api/experiments").json()
        assert [e["id"] for e in exp_list] == ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
        for exp_json in exp_list:
            parsed = ExperimentResult.model_validate(exp_json)
            exp_file = store / "experiments" / f"{parsed.id}.json"
            disk_raw = json.loads(exp_file.read_text(encoding="utf-8"))
            assert parsed == ExperimentResult.model_validate(disk_raw)
        assert client.get("/api/experiments/E2").json()["id"] == "E2"
        assert client.get("/api/experiments/not_real").status_code == 404


def test_defect_07_08_09_regressions_and_clean_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DEFECT-07 WS sync, DEFECT-08 120/min session+IP, DEFECT-09 locking, clean clone."""
    import app.services.dataset_source as ds_mod

    monkeypatch.setattr(ds_mod, "REPO_ROOT", tmp_path / "no_repo_data")
    assert Settings().MUTATION_RATE_LIMIT_PER_MIN == 120

    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{(tmp_path / 'defects.db').as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
        )
    )
    with TestClient(app) as client:
        # DEFECT-07: pause replay, post fault, check first WS frame reflects failed modality
        ws_hdr = {"X-Session-ID": "sess_d07"}
        assert client.post("/api/replay/pause", headers=ws_hdr).status_code == 200
        flt = client.post(
            "/api/failures",
            json={"modality": "acoustic", "type": "noise", "severity": 1.0},
            headers=ws_hdr,
        )
        assert flt.status_code == 200
        with client.websocket_connect("/ws/stream", headers=ws_hdr) as ws_faulted:
            first_frame = StreamFrame.model_validate(ws_faulted.receive_json())
            aco_ws = next(m for m in first_frame.modalities if m.modality == Modality.ACOUSTIC)
            assert aco_ws.weight == 0.0
            assert aco_ws.recovery_phase == RecoveryPhase.FAILED

        assert (
            client.delete(f"/api/failures/{flt.json()['fault_id']}", headers=ws_hdr).status_code
            == 200
        )
        with client.websocket_connect("/ws/stream", headers=ws_hdr) as ws_restored:
            restored_frame = StreamFrame.model_validate(ws_restored.receive_json())
            aco_clean = next(
                m for m in restored_frame.modalities if m.modality == Modality.ACOUSTIC
            )
            assert aco_clean.weight > 0.0
            assert aco_clean.recovery_phase == RecoveryPhase.HEALTHY

        # DEFECT-08: rate limit keyed by session_id + IP at 120/min across sessions on same IP
        for idx in range(120):
            r = client.post("/api/replay/pause", headers={"X-Session-ID": "sess_alpha"})
            assert r.status_code == 200, f"sess_alpha blocked early at {idx}"
        blocked = client.post("/api/replay/pause", headers={"X-Session-ID": "sess_alpha"})
        assert blocked.status_code == 429
        other_tab = client.post("/api/replay/pause", headers={"X-Session-ID": "sess_beta"})
        assert other_tab.status_code == 200

        # DEFECT-09: concurrent seek/start/step calls under same session never raise 500
        def _race_op(i: int) -> int:
            if i % 3 == 0:
                return client.post(
                    "/api/replay/seek",
                    json={"seq": i % 10},
                    headers={"X-Session-ID": "sess_race"},
                ).status_code
            if i % 3 == 1:
                return client.post(
                    "/api/replay/start",
                    json={"run_id": "dataset16", "speed": 2.0},
                    headers={"X-Session-ID": "sess_race"},
                ).status_code
            trust_res = client.get("/api/trust/latest", headers={"X-Session-ID": "sess_race"})
            return trust_res.status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(_race_op, range(24)))
        assert all(code == 200 for code in statuses)

        # Clean-clone /api/experiments readable without local ml/ directory
        exps: list[Any] = client.get("/api/experiments").json()
        assert len(exps) == 7
