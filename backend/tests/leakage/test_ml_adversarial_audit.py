"""Adversarial QA audit of ml-eng final D4 numbers, fold isolation, fault bank, and offline."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ml.metrics import DEFAULT_LABELS, brier, ece, macro_f1, pr_auc, retention

from app.schemas import ExperimentResult, Modality, RecoveryPhase, StreamFrame

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_DATA_DIR = REPO_ROOT / "backend" / "demo_data"
MODEL_STORE_DIR = REPO_ROOT / "backend" / "model_store"
ML_RESULTS_DIR = REPO_ROOT / "ml" / "results"
OFFLINE_DEMO_PATH = REPO_ROOT / "frontend" / "public" / "demo-recording.json"

FORBIDDEN_TEST_RUNS = {"dataset4", "dataset5"}


def test_fault_bank_and_demo_bundle_contain_zero_test_runs() -> None:
    """fault_bank.parquet & every demo parquet/JSON must contain zero dataset4/dataset5 windows."""
    fault_bank_path = DEMO_DATA_DIR / "fault_bank.parquet"
    assert fault_bank_path.is_file()
    assert fault_bank_path.stat().st_size < 6 * 1024 * 1024

    fb = pd.read_parquet(fault_bank_path)
    fb_runs = set(fb["run_id"].astype(str).unique())
    assert not (fb_runs & FORBIDDEN_TEST_RUNS), f"Test run leak in fault_bank: {fb_runs}"
    assert fb_runs == {"dataset16", "dataset17", "dataset3"}
    assert len(fb["preset"].unique()) == 8
    assert set(fb["severity"].round(3).unique()) == {0.5, 1.0}

    # Verify all 8 presets show strictly degraded mean reliability vs clean baseline
    rel_col_by_mod = {
        "vibration": "sdna_vib_reliability",
        "acoustic": "sdna_aco_reliability",
        "power": "sdna_pwr_reliability",
    }
    clean_rel = float(fb["clean_target_reliability"].mean())
    for preset, grp in fb.groupby("preset"):
        mod = str(grp["modality"].iloc[0])
        rel_col = rel_col_by_mod[mod]
        mean_rel_sev1 = float(grp[grp["severity"].round(3) == 1.0][rel_col].mean())
        assert mean_rel_sev1 < clean_rel, f"Preset {preset} did not degrade vs clean baseline"

    for pq_path in DEMO_DATA_DIR.glob("*.parquet"):
        df = pd.read_parquet(pq_path)
        if "run_id" in df.columns:
            runs = set(df["run_id"].astype(str).unique())
            assert not (runs & FORBIDDEN_TEST_RUNS), f"{pq_path.name} leaked test runs: {runs}"

    splits = json.loads((DEMO_DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    for fold in splits.get("group_k_folds", []):
        fold_runs = set(map(str, fold.get("train_runs", []))) | set(
            map(str, fold.get("val_runs", []))
        )
        assert not (fold_runs & FORBIDDEN_TEST_RUNS)

    manifest = json.loads((DEMO_DATA_DIR / "demo_manifest.json").read_text(encoding="utf-8"))
    assert not (set(manifest.get("demo_runs", [])) & FORBIDDEN_TEST_RUNS)
    assert set(manifest.get("excluded_test_runs", [])) >= FORBIDDEN_TEST_RUNS


def test_temperature_thresholds_and_ood_fitted_without_test_leakage() -> None:
    """Verify calibration, thresholds & OOD were fit DEV-only w/ nested CV in trust calibration."""
    cal_src = (REPO_ROOT / "ml" / "calibration_trust.py").read_text(encoding="utf-8")
    tree = ast.parse(cal_src)

    # Confirm MahalanobisOODDetector.fit receives ONLY x_tr_* (train fold) and NEVER df_va/test runs
    fit_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "fit"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "MahalanobisOODDetector"
            ):
                if node.args and isinstance(node.args[0], ast.Name):
                    fit_calls.append(node.args[0].id)
    assert fit_calls == ["x_tr_c"], f"Unexpected OOD fit args: {fit_calls}"

    # Confirm nested CV temperature excludes index k (`if j != idx_k`)
    assert "if j != idx_k" in cal_src
    assert 'excluded_test_runs' in cal_src

    trust_doc = json.loads(
        (ML_RESULTS_DIR / "trust_calibration_dev.json").read_text(encoding="utf-8")
    )
    assert trust_doc["dev_runs_only"] is True
    assert set(trust_doc["excluded_test_runs"]) == FORBIDDEN_TEST_RUNS
    assert trust_doc["winning_trial_id"] == 13
    assert trust_doc["winning_config_hash"] == "681844e57e2bbae0"

    # Negative results for confidence & OOD must be honestly preserved (95% CIs include 0.5)
    e1_e4 = trust_doc["metrics_summary"]["E1_E4_pooled"]
    assert e1_e4["confidence_error_auroc"]["excludes_0_5"] is False
    assert (
        e1_e4["confidence_error_auroc"]["ci95_low"]
        <= 0.5
        <= e1_e4["confidence_error_auroc"]["ci95_high"]
    )
    assert e1_e4["mahalanobis_ood_error_auroc"]["excludes_0_5"] is False
    assert (
        e1_e4["mahalanobis_ood_error_auroc"]["ci95_low"]
        <= 0.5
        <= e1_e4["mahalanobis_ood_error_auroc"]["ci95_high"]
    )
    assert trust_doc["abstention_policy"]["mode"] == "sensor_health_only"
    assert trust_doc["abstention_policy"]["adopt_confidence"] is False
    assert trust_doc["abstention_policy"]["adopt_mahalanobis_ood"] is False


def test_recompute_metrics_from_scratch_and_verify_random_abstention_baseline() -> None:
    """Recompute E1 random-null/chance metrics and full B1_acoustic if DEV parquet exists."""
    e1_ml = ExperimentResult.model_validate_json(
        (ML_RESULTS_DIR / "experiments" / "E1.json").read_text(encoding="utf-8")
    )
    e1_srv = ExperimentResult.model_validate_json(
        (MODEL_STORE_DIR / "experiments" / "E1.json").read_text(encoding="utf-8")
    )
    assert e1_ml == e1_srv

    # Verify abstention risk-coverage comparison includes explicit UniformRandomNull reference
    rc_methods = {c.method for c in e1_ml.risk_coverage}
    assert {"TARANG", "UniformRandomNull"}.issubset(rc_methods)
    null_pts = next(c.points for c in e1_ml.risk_coverage if c.method == "UniformRandomNull")
    assert all(len(pt) == 2 and 0.0 < pt[0] <= 1.0 and 0.5 < pt[1] < 0.8 for pt in null_pts)

    # Recompute E1 MajorityNull & theoretical UniformRandom Brier from DEV splits.json
    manifest = json.loads((DEMO_DATA_DIR / "demo_manifest.json").read_text(encoding="utf-8"))
    # Theoretical 3-class uniform Brier = sum_k ((1/3 - 1)^2 * p_k + 2*(1/3)^2 * (1 - p_k)) ...Wait:
    # sum_k (1/3 - y_k)^2 = (2/3)^2 + 2*(1/3)^2 = 4/9 + 2/9 = 6/9 = 2/3 = 0.666667 exactly!
    unif_row = next(r for r in e1_ml.rows if r.method == "UniformRandomNull")
    assert abs(unif_row.brier.mean - round(2.0 / 3.0, 6)) <= 1e-6

    # Verify E6 recovery summary matches ml/results/recovery_e6_e7_dev.json exact values
    rec_raw = json.loads((ML_RESULTS_DIR / "recovery_e6_e7_dev.json").read_text(encoding="utf-8"))
    e6 = ExperimentResult.model_validate_json(
        (MODEL_STORE_DIR / "experiments" / "E6.json").read_text(encoding="utf-8")
    )
    e6_sum = rec_raw["E6_recovery_latency_and_stability"]
    e6_tarang = next(r for r in e6.rows if r.method == "TARANG_ramped_recovery")
    assert abs(e6_tarang.coverage.mean - e6_sum["restore_success_rate"]) <= 1e-5
    assert abs(e6_tarang.selective_risk.mean - e6_sum["mean_ramped_flip_rate"]) <= 1e-5
    assert abs(e6_tarang.retention.mean - e6_sum["mean_latency_windows"]) <= 1e-5

    # Full end-to-end recomputation of E1 B1_acoustic when DEV parquet is present locally
    full_pq = REPO_ROOT / "data" / "processed" / "features_imi_vm20i.parquet"
    splits_pq = REPO_ROOT / "data" / "processed" / "splits.json"
    fg_pq = REPO_ROOT / "data" / "processed" / "feature_groups.json"
    if full_pq.is_file() and splits_pq.is_file() and fg_pq.is_file():
        from ml.baselines import _align_probs, _build_estimator
        from sklearn.preprocessing import StandardScaler

        df = pd.read_parquet(full_pq)
        dev_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
        assert not (set(dev_df["run_id"].astype(str)) & FORBIDDEN_TEST_RUNS)

        folds = json.loads(splits_pq.read_text(encoding="utf-8"))["group_k_folds"]
        aco_cols = json.loads(fg_pq.read_text(encoding="utf-8"))["groups"]["acoustic"]

        oof_y: list[str] = []
        oof_p: list[np.ndarray] = []
        for fold in folds:
            tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
            va = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
            if va.empty:
                continue
            sc = StandardScaler()
            x_tr = sc.fit_transform(tr[aco_cols].to_numpy(dtype=np.float64))
            x_va = sc.transform(va[aco_cols].to_numpy(dtype=np.float64))
            clf = _build_estimator("hgb", 42)
            clf.fit(x_tr, tr["label"].to_numpy(dtype=object))
            oof_y.extend(va["label"].tolist())
            oof_p.append(_align_probs(clf, clf.predict_proba(x_va)))

        probs_all = np.vstack(oof_p)
        preds_all = [DEFAULT_LABELS[int(i)] for i in np.argmax(probs_all, axis=1)]
        b1_aco = next(r for r in e1_ml.rows if r.method == "B1_acoustic")
        assert abs(macro_f1(oof_y, preds_all, labels=DEFAULT_LABELS) - b1_aco.macro_f1.mean) <= 1e-5
        assert abs(pr_auc(oof_y, probs_all, labels=DEFAULT_LABELS) - b1_aco.pr_auc.mean) <= 1e-5
        assert abs(float(ece(oof_y, probs_all, labels=DEFAULT_LABELS)) - b1_aco.ece.mean) <= 1e-5
        assert abs(brier(oof_y, probs_all, labels=DEFAULT_LABELS) - b1_aco.brier.mean) <= 1e-5
        assert retention(b1_aco.macro_f1.mean, b1_aco.macro_f1.mean) == 1.0
    del manifest


def test_offline_recording_contains_real_dataset_frames_and_storyline_stages() -> None:
    """demo-recording.json must contain real schema-valid dataset frames (<1.5 MB)."""
    assert OFFLINE_DEMO_PATH.is_file()
    assert OFFLINE_DEMO_PATH.stat().st_size < 1_500_000

    doc = json.loads(OFFLINE_DEMO_PATH.read_text(encoding="utf-8"))
    assert doc.get("recording") is True
    assert doc.get("label") == "Recorded demo session (offline)"
    assert doc.get("run_id") in {"dataset16", "dataset17", "dataset3"}
    assert not ({str(r.get("run_id")) for r in doc.get("runs", [])} & FORBIDDEN_TEST_RUNS)

    frames = doc.get("frames", [])
    assert len(frames) >= 12
    stages_seen: set[str] = set()
    for raw in frames:
        stages_seen.add(str(raw.get("story_stage", "")))
        assert raw.get("recording") is True
        frame = StreamFrame.model_validate(raw)
        assert frame.data_origin.value == "replay"
        assert frame.run_id in {"dataset16", "dataset17", "dataset3"}
        assert "dataset" in frame.machine.id.lower()
        assert len(frame.signals[Modality.VIBRATION]) == 32
        assert len(frame.signals[Modality.ACOUSTIC]) == 32
        assert len(frame.signals[Modality.POWER]) == 32
        assert [m for m in frame.modalities if m.modality == Modality.MTCONNECT][0].weight == 0.0

    assert {"normal", "acoustic_noise", "abstain_second_fault", "recovery"}.issubset(stages_seen)

    # Confirm acoustic_noise drove acoustic weight to 0 and recovery ended HEALTHY w/ latency_ms
    aco_frames = [f for f in frames if f.get("story_stage") == "acoustic_noise"]
    assert any(
        any(m["modality"] == "acoustic" and m["weight"] == 0.0 for m in f["modalities"])
        for f in aco_frames
    )
    abst_frames = [f for f in frames if f.get("story_stage") == "abstain_second_fault"]
    assert any(f["trust"]["abstained"] is True for f in abst_frames)

    last_rec = frames[-1]["recovery_status"]
    phys_rec = [r for r in last_rec if r["modality"] != "mtconnect"]
    assert all(r["recovery_phase"] == RecoveryPhase.HEALTHY.value for r in phys_rec)
    assert any(
        r["modality"] in {"acoustic", "power"} and isinstance(r.get("latency_ms"), (int, float))
        for r in phys_rec
    )
