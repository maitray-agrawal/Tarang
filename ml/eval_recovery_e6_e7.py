"""Evaluate E6 (recovery latency & stability) and E7 (drifted-sensor false-restore) on DEV."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor
from app.schemas import FailureType, Modality, RecoveryPhase
from app.sensor_intelligence.recovery import RecoveryStateMachine
from app.sensor_intelligence.signal_dna import SignalDNAModel

from ml.baselines import load_dev_inputs
from ml.calibration_trust import apply_temperature
from ml.fault_injector import corrupt_1d_array
from ml.metrics import DEFAULT_LABELS
from ml.tarang_trainer import (
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    prepare_dev_cached_corruptions,
)

DEMO_RUNS: tuple[str, ...] = ("dataset16", "dataset17", "dataset3")


def _apply_weighted_fusion(
    model: Any,
    x_row: dict[str, np.ndarray],
    rel_vec: np.ndarray,
    avail_vec: np.ndarray,
    weight_mult: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one window through TarangFusionNet applying recovery weight multipliers."""
    model.eval()
    with torch.no_grad():
        xt = {m: torch.from_numpy(x_row[m]) for m in PHYSICAL_MODALITIES}
        rt = torch.from_numpy(rel_vec.astype(np.float32))
        at = torch.from_numpy(avail_vec.astype(np.float32))
        emb = model.encoders(xt)
        emb_list = [emb[m] for m in PHYSICAL_MODALITIES]
        _, raw_w = model.fusion(emb_list, rt, at)
        scaled_w = raw_w * torch.from_numpy(weight_mult.astype(np.float32))
        row_sum = scaled_w.sum(dim=-1, keepdim=True)
        norm_w = torch.where(
            row_sum > 1e-12,
            scaled_w / row_sum.clamp_min(1e-12),
            raw_w,
        )
        stacked_e = torch.stack(emb_list, dim=1)
        z = torch.sum(norm_w.unsqueeze(-1) * stacked_e, dim=1)
        probs, _, _ = model.head(z)
    return probs.numpy().astype(np.float64), norm_w.numpy().astype(np.float64)


def run_recovery_evaluation(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    demo_dir: Path = BACKEND_DIR / "demo_data",
    trust_json: Path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json",
    output_json: Path = REPO_ROOT / "ml" / "results" / "recovery_e6_e7_dev.json",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    """Run DEV-only E6 & E7 evaluation using promoted Trial 13 + Signal DNA."""
    trust_doc = json.loads(trust_json.read_text(encoding="utf-8"))
    wc = trust_doc["winning_config"]
    cfg = TarangTrainConfig(
        dropout_p=float(wc["dropout_p"]),
        emb_dim=int(wc["emb_dim"]),
        weight_decay=float(wc["weight_decay"]),
        lr=float(wc["lr"]),
        ridge_alpha=float(wc.get("ridge_alpha", 10.0)),
    )
    deploy_temp = float(trust_doc["deploy_temperature"])

    dev_df, splits, fg = load_dev_inputs(data_dir)
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    noise_df = prepare_dev_cached_corruptions(data_dir=data_dir)

    # Train 5-seed ensemble strictly on non-demo DEV train runs (dataset16/17/3 held out for seq sim)
    # Wait: demo runs include dataset17 (train) + dataset16, dataset3 (val); fit preprocessor/models
    # excluding the currently evaluated run_id using existing group folds so zero run leakage occurs.
    folds = splits["group_k_folds"]
    run_to_fold: dict[str, dict[str, Any]] = {}
    for rid in DEMO_RUNS:
        for fold in folds:
            if rid in fold["val_runs"] and not dev_df[dev_df["run_id"] == rid].empty:
                run_to_fold[rid] = fold
                break
        if rid not in run_to_fold:
            # Fallback to any fold where rid is not in val? No, dataset17 is in train of fold 0..4,
            # so construct strict LORO fold (train = dev runs != rid).
            run_to_fold[rid] = {
                "fold": 99,
                "train_runs": [r for r in splits["fold_population_run_ids"] if r != rid],
                "val_runs": [rid],
            }

    dna = SignalDNAModel.load(BACKEND_DIR / "model_store" / "signal_dna.joblib")
    sig_df = pd.read_parquet(demo_dir / "signal_store_imi_vm20i.parquet")
    feat_demo = pd.read_parquet(demo_dir / "features_imi_vm20i.parquet")
    bank_df = pd.read_parquet(demo_dir / "fault_bank.parquet")

    e6_runs: list[dict[str, Any]] = []
    e7_trials: list[dict[str, Any]] = []

    for rid in DEMO_RUNS:
        bad_runs = {rid} & {"dataset4", "dataset5"}
        if bad_runs:
            raise ValueError(f"Refusing test runs: {bad_runs}")

        fold = run_to_fold[rid]
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_run_feat = (
            feat_demo[feat_demo["run_id"] == rid].sort_values("t_start_s").reset_index(drop=True)
        )
        df_run_sig = sig_df[sig_df["run_id"] == rid].sort_values("seq").reset_index(drop=True)

        prep = FoldResidualizedPreprocessor.fit(
            df_tr, groups, power_linked, ridge_alpha=cfg.ridge_alpha
        )
        x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(df_tr, noise_df, prep, groups)
        models = [
            _train_tarang_fold(
                x_tr_clean=x_tr_c,
                x_tr_noise=x_tr_n,
                s_tr=s_tr,
                y_tr=df_tr["label"].to_numpy(dtype=object),
                groups=groups,
                cfg=cfg,
                seed=sd + 700,
            )
            for sd in seeds
        ]

        # E6: Acoustic failure (windows 2..4) -> reconnect at window 5 -> measure latency & stability
        sm = RecoveryStateMachine()
        n_win = len(df_run_sig)
        fail_start = min(2, max(0, n_win - 12))
        fail_end = min(fail_start + 3, n_win - 1)
        x_clean_seq = prep.transform(df_run_feat)

        ramped_preds: list[str] = []
        abrupt_preds: list[str] = []
        ramped_w_aco: list[float] = []
        abrupt_w_aco: list[float] = []
        restored_at_idx: int | None = None
        t_rec_wall0 = 0.0
        wall_ms_to_restore: float | None = None

        bank_noise = bank_df[
            (bank_df["run_id"] == rid)
            & (bank_df["preset"] == "noise_acoustic")
            & (bank_df["severity"] == 1.0)
        ].set_index("window_id")

        for idx in range(n_win):
            row_s = df_run_sig.iloc[idx]
            row_f = df_run_feat.iloc[idx]
            wid = str(row_s["window_id"])
            is_faulted_phase = fail_start <= idx < fail_end

            vib_sig = np.asarray(json.loads(row_s["vibration_json"]), dtype=np.float64)
            aco_sig = (
                np.asarray(json.loads(bank_noise.loc[wid, "acoustic_json"]), dtype=np.float64)
                if is_faulted_phase
                else np.asarray(json.loads(row_s["acoustic_json"]), dtype=np.float64)
            )
            nat_gap = bool(row_s["natural_mtc_gap"])
            pwr_sig = (
                np.empty(0, dtype=np.float64)
                if nat_gap
                else np.asarray(json.loads(row_s["power_json"]), dtype=np.float64)
            )

            res_v = dna.predict_one("vibration", vib_sig)
            res_a = dna.predict_one(
                "acoustic", aco_sig, meta={"is_injected_fault": is_faulted_phase}
            )
            res_p = dna.predict_one(
                "power",
                pwr_sig,
                meta={
                    "natural_mtc_gap": nat_gap,
                    "is_injected_fault": False,
                    "pwr_sample_count": float(row_f["pwr_sample_count"]),
                    "pwr_gap_ratio": float(row_f["pwr_gap_ratio"]),
                },
            )

            if idx == fail_start:
                sm.mark_failed(Modality.ACOUSTIC, reason="E6 acoustic noise failure")
            if idx == fail_end:
                t_rec_wall0 = time.perf_counter()
                sm.start_reconnect(Modality.ACOUSTIC)

            if idx >= fail_start:
                sm.step_modality(
                    Modality.ACOUSTIC,
                    reliability=float(res_a["reliability"]),
                    failure_type=str(res_a["failure_type"]),
                    signal_dna_features=res_a["features"],
                )
            if (
                idx >= fail_end
                and restored_at_idx is None
                and sm.tracker(Modality.ACOUSTIC).phase == RecoveryPhase.HEALTHY
            ):
                restored_at_idx = idx
                wall_ms_to_restore = (time.perf_counter() - t_rec_wall0) * 1000.0

            mults = sm.multipliers()
            mult_vec = np.array(
                [[mults["vibration"], mults["acoustic"], mults["power"]]], dtype=np.float32
            )
            abrupt_mult_vec = np.array(
                [[1.0, 0.0 if is_faulted_phase else 1.0, 1.0]], dtype=np.float32
            )
            avail_vec = np.array(
                [[1.0, 0.0 if is_faulted_phase else 1.0, 1.0]], dtype=np.float32
            )
            rel_vec = np.array(
                [[res_v["reliability"], res_a["reliability"], res_p["reliability"]]],
                dtype=np.float32,
            )

            x_win = {m: x_clean_seq[m][idx : idx + 1] for m in PHYSICAL_MODALITIES}
            if is_faulted_phase and wid in bank_noise.index:
                feat_row_df = pd.DataFrame([bank_noise.loc[wid]])
                x_win["acoustic"] = prep.transform(feat_row_df)["acoustic"]

            pr_ramped_list, w_ramped_list = [], []
            pr_abrupt_list, w_abrupt_list = [], []
            for mdl in models:
                p_r, w_r = _apply_weighted_fusion(mdl, x_win, rel_vec, avail_vec, mult_vec)
                p_a, w_a = _apply_weighted_fusion(mdl, x_win, rel_vec, avail_vec, abrupt_mult_vec)
                pr_ramped_list.append(p_r)
                w_ramped_list.append(w_r)
                pr_abrupt_list.append(p_a)
                w_abrupt_list.append(w_a)

            p_r_cal = apply_temperature(np.mean(pr_ramped_list, axis=0), deploy_temp)[0]
            p_a_cal = apply_temperature(np.mean(pr_abrupt_list, axis=0), deploy_temp)[0]
            ramped_preds.append(DEFAULT_LABELS[int(np.argmax(p_r_cal))])
            abrupt_preds.append(DEFAULT_LABELS[int(np.argmax(p_a_cal))])
            ramped_w_aco.append(float(np.mean(w_ramped_list, axis=0)[0, 1]))
            abrupt_w_aco.append(float(np.mean(w_abrupt_list, axis=0)[0, 1]))

        # Compute E6 stability metrics over post-reconnect window [fail_end : end]
        sl = slice(fail_end, n_win)
        r_post = ramped_preds[sl]
        a_post = abrupt_preds[sl]
        w_r_post = np.asarray(ramped_w_aco[sl], dtype=np.float64)
        w_a_post = np.asarray(abrupt_w_aco[sl], dtype=np.float64)

        def _flip_rate(seq: list[str]) -> float:
            if len(seq) < 2:
                return 0.0
            flips = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
            return float(flips / (len(seq) - 1))

        lat_wins = int(restored_at_idx - fail_end) if restored_at_idx is not None else -1
        e6_runs.append(
            {
                "run_id": rid,
                "n_windows": n_win,
                "restored": restored_at_idx is not None,
                "recovery_latency_windows": lat_wins,
                "recovery_latency_wall_ms": (
                    round(wall_ms_to_restore, 3) if wall_ms_to_restore is not None else None
                ),
                "ramped_pred_flip_rate": round(_flip_rate(r_post), 6),
                "abrupt_pred_flip_rate": round(_flip_rate(a_post), 6),
                "ramped_max_weight_jump": round(
                    float(np.max(np.abs(np.diff(w_r_post)))) if w_r_post.size > 1 else 0.0, 6
                ),
                "abrupt_max_weight_jump": round(
                    float(np.max(np.abs(np.diff(w_a_post)))) if w_a_post.size > 1 else 0.0, 6
                ),
            }
        )

        # E7: Drifted sensor recovery attempt (vibration drift across severities 0.25, 0.5, 1.0)
        for sev in (0.25, 0.5, 1.0):
            rng_drift = np.random.default_rng(int(42 + sev * 100))
            sm_full = RecoveryStateMachine()
            sm_full.mark_failed(Modality.VIBRATION, reason=f"Drift sev={sev}")
            sm_full.start_reconnect(Modality.VIBRATION)

            # Ablation without explicit drift_mean_z / drift_slope_z bounds
            sm_nodrift = RecoveryStateMachine(max_drift_mean_z=1e9, max_drift_slope_z=1e9)
            sm_nodrift.mark_failed(Modality.VIBRATION, reason=f"Drift sev={sev}")
            sm_nodrift.start_reconnect(Modality.VIBRATION)

            false_restored_full = False
            false_restored_nodrift = False
            stream_len = min(15, n_win)
            for idx in range(stream_len):
                clean_vib = np.asarray(
                    json.loads(df_run_sig.iloc[idx]["vibration_json"]), dtype=np.float64
                )
                drifted_vib, _ = corrupt_1d_array(
                    clean_vib, fault_type=FailureType.DRIFT, severity=sev, rng=rng_drift
                )
                out_d = dna.predict_one(
                    "vibration", drifted_vib, meta={"is_injected_fault": False}
                )
                ev1 = sm_full.step_modality(
                    Modality.VIBRATION,
                    reliability=float(out_d["reliability"]),
                    failure_type=str(out_d["failure_type"]),
                    signal_dna_features=out_d["features"],
                )
                ev2 = sm_nodrift.step_modality(
                    Modality.VIBRATION,
                    reliability=float(out_d["reliability"]),
                    failure_type=str(out_d["failure_type"]),
                    signal_dna_features=out_d["features"],
                )
                if ev1["phase"] in (RecoveryPhase.RESTORING.value, RecoveryPhase.HEALTHY.value):
                    false_restored_full = True
                if ev2["phase"] in (RecoveryPhase.RESTORING.value, RecoveryPhase.HEALTHY.value):
                    false_restored_nodrift = True

            e7_trials.append(
                {
                    "run_id": rid,
                    "modality": "vibration",
                    "drift_severity": sev,
                    "windows_tested": stream_len,
                    "false_restore_full_gate": false_restored_full,
                    "rollbacks_full_gate": sm_full.tracker(Modality.VIBRATION).rollback_count,
                    "false_restore_no_drift_ablation": false_restored_nodrift,
                }
            )

    restored_runs = [r for r in e6_runs if r["restored"]]
    false_restore_rate = (
        sum(1 for t in e7_trials if t["false_restore_full_gate"]) / max(1, len(e7_trials))
    )
    false_restore_ablation = (
        sum(1 for t in e7_trials if t["false_restore_no_drift_ablation"]) / max(1, len(e7_trials))
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "seeds": list(seeds),
        "E6_recovery_latency_and_stability": {
            "runs_evaluated": e6_runs,
            "restore_success_rate": round(len(restored_runs) / max(1, len(e6_runs)), 6),
            "mean_latency_windows": round(
                float(np.mean([r["recovery_latency_windows"] for r in restored_runs]))
                if restored_runs
                else -1.0,
                4,
            ),
            "mean_latency_wall_ms": round(
                float(np.mean([r["recovery_latency_wall_ms"] for r in restored_runs]))
                if restored_runs
                else -1.0,
                4,
            ),
            "mean_ramped_flip_rate": round(
                float(np.mean([r["ramped_pred_flip_rate"] for r in e6_runs])), 6
            ),
            "mean_abrupt_flip_rate": round(
                float(np.mean([r["abrupt_pred_flip_rate"] for r in e6_runs])), 6
            ),
            "mean_ramped_max_weight_jump": round(
                float(np.mean([r["ramped_max_weight_jump"] for r in e6_runs])), 6
            ),
            "mean_abrupt_max_weight_jump": round(
                float(np.mean([r["abrupt_max_weight_jump"] for r in e6_runs])), 6
            ),
        },
        "E7_drifted_sensor_false_restore": {
            "n_trials": len(e7_trials),
            "false_restore_rate": round(float(false_restore_rate), 6),
            "false_restore_rate_no_drift_ablation": round(float(false_restore_ablation), 6),
            "trials": e7_trials,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DEV E6 recovery and E7 drift safety.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    rep = run_recovery_evaluation(seeds=tuple(args.seeds))
    print(
        json.dumps(
            {
                "E6": {
                    k: v
                    for k, v in rep["E6_recovery_latency_and_stability"].items()
                    if k != "runs_evaluated"
                },
                "E7": {
                    k: v
                    for k, v in rep["E7_drifted_sensor_false_restore"].items()
                    if k != "trials"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
