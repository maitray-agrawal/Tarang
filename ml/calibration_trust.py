"""Final model re-selection, nested validation trust calibration, Mahalanobis OOD & risk-coverage."""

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
import tracemalloc
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor

from ml.baselines import load_dev_inputs
from ml.diagnostics.core import _safe_balanced_accuracy
from ml.metrics import (
    DEFAULT_LABELS,
    brier,
    coverage,
    ece,
    macro_f1,
    risk_coverage_curve,
    selective_risk,
)
from ml.tarang_trainer import (
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    predict_tarang_scenario,
    prepare_dev_cached_corruptions,
)

LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(DEFAULT_LABELS)}


@dataclass
class MahalanobisOODDetector:
    """Fold-local regularized per-modality Mahalanobis OOD distance estimator."""

    means: dict[str, np.ndarray]
    precisions: dict[str, np.ndarray]
    dims: dict[str, int]
    reg: float = 1e-2

    @classmethod
    def fit(
        cls,
        x_train_by_mod: dict[str, np.ndarray],
        *,
        reg: float = 1e-2,
    ) -> MahalanobisOODDetector:
        """Fit per-modality mean and regularized precision strictly on TRAIN data."""
        means: dict[str, np.ndarray] = {}
        precisions: dict[str, np.ndarray] = {}
        dims: dict[str, int] = {}
        for mod in PHYSICAL_MODALITIES:
            X = np.asarray(x_train_by_mod[mod], dtype=np.float64)
            d = int(X.shape[1])
            mu = np.mean(X, axis=0)
            centered = X - mu
            cov = (centered.T @ centered) / max(1, X.shape[0] - 1)
            cov_reg = cov + reg * np.eye(d, dtype=np.float64)
            inv_cov = np.linalg.pinv(cov_reg)
            means[mod] = mu
            precisions[mod] = inv_cov
            dims[mod] = d
        return cls(means=means, precisions=precisions, dims=dims, reg=reg)

    def score(
        self,
        x_by_mod: dict[str, np.ndarray],
        avail_mask: np.ndarray,
    ) -> np.ndarray:
        """Compute RMS dimension-normalized Mahalanobis distance over AVAILABLE modalities."""
        n = int(avail_mask.shape[0])
        sq_sum = np.zeros(n, dtype=np.float64)
        n_avail = np.zeros(n, dtype=np.float64)
        for m_idx, mod in enumerate(PHYSICAL_MODALITIES):
            X = np.nan_to_num(
                np.asarray(x_by_mod[mod], dtype=np.float64),
                nan=0.0,
                posinf=1e6,
                neginf=-1e6,
            )
            diff = X - self.means[mod]
            # quadratic form row-wise: diag(diff @ P @ diff.T)
            quad = np.sum((diff @ self.precisions[mod]) * diff, axis=1)
            d_norm_sq = np.maximum(0.0, quad) / max(1, self.dims[mod])
            mask_m = (avail_mask[:, m_idx] > 0.5).astype(np.float64)
            sq_sum += mask_m * d_norm_sq
            n_avail += mask_m
        denom = np.maximum(1.0, n_avail)
        return np.sqrt(sq_sum / denom)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reg": float(self.reg),
            "means": {m: self.means[m].astype(np.float32) for m in PHYSICAL_MODALITIES},
            "precisions": {m: self.precisions[m].astype(np.float32) for m in PHYSICAL_MODALITIES},
            "dims": dict(self.dims),
        }


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale probabilities cleanly in log-space by positive scalar temperature T."""
    t = max(1e-3, float(temperature))
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    scaled_logits = np.log(p) / t
    scaled_logits -= np.max(scaled_logits, axis=1, keepdims=True)
    exp_l = np.exp(scaled_logits)
    out = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    return out


def fit_temperature(probs: np.ndarray, y_true_idx: np.ndarray) -> float:
    """Fit scalar temperature T in [0.1, 10.0] minimizing cross-entropy NLL."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    log_p = np.log(p)
    rows = np.arange(len(y_true_idx))

    def _nll(t_val: float) -> float:
        scaled = log_p / t_val
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_z = np.log(np.sum(np.exp(scaled), axis=1))
        chosen = scaled[rows, y_true_idx]
        return float(np.mean(log_z - chosen))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def error_auroc_with_run_cluster_ci(
    y_error: np.ndarray,
    error_scores: np.ndarray,
    run_ids: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 101,
) -> dict[str, Any]:
    """Compute error-prediction AUROC + 1,000-rep run-cluster 95% CI."""
    if len(set(y_error.tolist())) < 2:
        return {
            "point_auroc": 0.5,
            "ci95_low": 0.5,
            "ci95_high": 0.5,
            "valid_replicates": 0,
            "excludes_0_5": False,
        }
    point = float(roc_auc_score(y_error, error_scores))
    unique_runs = sorted(set(run_ids.tolist()))
    idx_by_run = {r: np.where(run_ids == r)[0] for r in unique_runs}
    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        sampled_runs = rng.choice(unique_runs, size=len(unique_runs), replace=True)
        sel = np.concatenate([idx_by_run[r] for r in sampled_runs])
        yb = y_error[sel]
        if len(set(yb.tolist())) < 2:
            continue
        boot_vals.append(float(roc_auc_score(yb, error_scores[sel])))
    if not boot_vals:
        return {
            "point_auroc": round(point, 6),
            "ci95_low": round(point, 6),
            "ci95_high": round(point, 6),
            "valid_replicates": 0,
            "excludes_0_5": False,
        }
    arr = np.asarray(boot_vals, dtype=np.float64)
    lo = float(np.quantile(arr, 0.025))
    hi = float(np.quantile(arr, 0.975))
    return {
        "point_auroc": round(point, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "valid_replicates": len(boot_vals),
        "excludes_0_5": bool(lo > 0.5),
    }


def _random_abstention_curve(
    y_true: list[str],
    y_pred: list[str],
    target_coverages: list[float],
    *,
    n_draws: int = 1000,
    seed: int = 202,
) -> dict[float, dict[str, float]]:
    """Simulate 1,000 random abstention draws matching each coverage level."""
    n = len(y_true)
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    err = (yt != yp).astype(np.float64)
    rng = np.random.default_rng(seed)
    out: dict[float, dict[str, float]] = {}
    for cov in target_coverages:
        k = max(1, min(n, round(cov * n)))
        risks = np.empty(n_draws, dtype=np.float64)
        for d in range(n_draws):
            idx = rng.choice(n, size=k, replace=False)
            risks[d] = float(np.mean(err[idx]))
        out[round(float(cov), 4)] = {
            "mean": round(float(np.mean(risks)), 6),
            "ci95_low": round(float(np.quantile(risks, 0.025)), 6),
            "ci95_high": round(float(np.quantile(risks, 0.975)), 6),
        }
    return out


def _sample_curve_at_grid(
    y_true: list[str],
    probs: np.ndarray,
    scores_accept: np.ndarray,
    grid: list[float],
) -> list[dict[str, float]]:
    """Evaluate selective risk along descending acceptance score at coverage grid."""
    n = len(y_true)
    y_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(probs, axis=1)]
    err = (np.asarray(y_true, dtype=object) != np.asarray(y_pred, dtype=object)).astype(np.float64)
    order = np.argsort(-scores_accept, kind="mergesort")
    pts: list[dict[str, float]] = []
    for cov in grid:
        k = max(1, min(n, round(cov * n)))
        chosen = order[:k]
        pts.append(
            {
                "coverage": round(float(k / n), 4),
                "selective_risk": round(float(np.mean(err[chosen])), 6),
            }
        )
    return pts


def run_final_model_and_trust(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    search_summary_path: Path = REPO_ROOT / "ml" / "results" / "search_summary.json",
    output_json: Path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json",
    bench_log: Path = REPO_ROOT / "artifacts" / "logs" / "d4_trust_benchmark.json",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    target_coverage: float = 0.75,
    n_boot: int = 1000,
    n_random_draws: int = 1000,
) -> dict[str, Any]:
    """Train 5-seed promoted config on DEV folds, run nested calibration & OOD trust checks."""
    search_doc = json.loads(search_summary_path.read_text(encoding="utf-8"))
    w = search_doc["winning_trial"]
    cfg = TarangTrainConfig(
        dropout_p=float(w["dropout_p"]),
        emb_dim=int(w["emb_dim"]),
        weight_decay=float(w["weight_decay"]),
        lr=float(w["lr"]),
    )

    dev_df, splits, fg = load_dev_inputs(data_dir)
    folds = splits["group_k_folds"]
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    noise_df = prepare_dev_cached_corruptions(data_dir=data_dir)

    active_folds = [f for f in folds if not dev_df[dev_df["run_id"].isin(f["val_runs"])].empty]
    scenarios = ("E1", "E2", "E3", "E4")

    # Compute rule: time 1 fold / 1 seed first and log wall time + peak RAM
    tracemalloc.start()
    t0_bench = time.perf_counter()
    f0 = active_folds[0]
    df_tr0 = dev_df[dev_df["run_id"].isin(f0["train_runs"])].reset_index(drop=True)
    prep0 = FoldResidualizedPreprocessor.fit(df_tr0, groups, power_linked, ridge_alpha=cfg.ridge_alpha)
    x_tr0_c, x_tr0_n, s_tr0 = _prepare_noisy_tensors(df_tr0, noise_df, prep0, groups)
    _ = _train_tarang_fold(
        x_tr_clean=x_tr0_c,
        x_tr_noise=x_tr0_n,
        s_tr=s_tr0,
        y_tr=df_tr0["label"].to_numpy(dtype=object),
        groups=groups,
        cfg=cfg,
        seed=seeds[0] + int(f0["fold"]) * 13,
    )
    bench_wall = time.perf_counter() - t0_bench
    _, bench_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    projected_total_s = bench_wall * len(active_folds) * len(seeds)
    bench_record = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "job": "D4_ML_CORE_final_model_and_trust",
        "config_hash": cfg.config_hash(),
        "trial_id": int(w["trial_id"]),
        "single_fold_seed_wall_s": round(bench_wall, 4),
        "projected_total_wall_s": round(projected_total_s, 4),
        "peak_ram_mb": round(bench_peak_bytes / (1024 * 1024), 3),
        "run_locally": bool(projected_total_s < 7200.0 and bench_peak_bytes < 10 * 1024**3),
    }
    bench_log.parent.mkdir(parents=True, exist_ok=True)
    bench_log.write_text(json.dumps(bench_record, indent=2), encoding="utf-8")

    # Train 5 seeds per fold and gather raw ensemble OOF predictions + OOD scores + min sensor health
    fold_records: list[dict[str, Any]] = []
    for fold in active_folds:
        f_id = int(fold["fold"])
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_va = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
        bad_runs = (set(df_tr["run_id"].astype(str)) | set(df_va["run_id"].astype(str))) & {"dataset4", "dataset5"}
        if bad_runs:
            raise ValueError(f"Refusing non-DEV runs: {bad_runs}")

        prep = FoldResidualizedPreprocessor.fit(
            df_tr, groups, power_linked, ridge_alpha=cfg.ridge_alpha
        )
        x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(df_tr, noise_df, prep, groups)
        x_va_c, x_va_n, s_va = _prepare_noisy_tensors(df_va, noise_df, prep, groups)
        ood_fit = MahalanobisOODDetector.fit(x_tr_c, reg=1e-2)

        y_tr = df_tr["label"].to_numpy(dtype=object)
        y_va = df_va["label"].tolist()
        y_va_idx = np.array([LABEL_TO_IDX[y] for y in y_va], dtype=np.int64)
        rids_va = df_va["run_id"].astype(str).tolist()

        seed_probs: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios}
        for sd in seeds:
            model = _train_tarang_fold(
                x_tr_clean=x_tr_c,
                x_tr_noise=x_tr_n,
                s_tr=s_tr,
                y_tr=y_tr,
                groups=groups,
                cfg=cfg,
                seed=sd + f_id * 13,
            )
            for sc in scenarios:
                pr, _ = predict_tarang_scenario(
                    model, x_clean=x_va_c, x_noise=x_va_n, s_dict=s_va, scenario=sc
                )
                seed_probs[sc].append(pr)

        scen_data: dict[str, dict[str, Any]] = {}
        n_va = len(df_va)
        for sc in scenarios:
            ens_p = np.mean(seed_probs[sc], axis=0)
            avail = np.ones((n_va, 3), dtype=np.float32)
            x_use = {m: x_va_c[m] for m in PHYSICAL_MODALITIES}
            s_arr = s_va["clean"].copy()
            if sc == "E2":
                avail[:, 0] = 0.0
                x_use["vibration"] = np.zeros_like(x_va_c["vibration"])
                s_arr[:, 0] = 0.0
            elif sc == "E3":
                x_use["acoustic"] = x_va_n["acoustic"]
                s_arr[:, 1] = s_va["noise"][:, 1]
            elif sc == "E4":
                avail[:, 2] = 0.0
                x_use["power"] = np.zeros_like(x_va_c["power"])
                s_arr[:, 2] = 0.0

            ood_scores = ood_fit.score(x_use, avail)
            min_health = np.min(
                np.where(avail > 0.5, s_arr, 1.0),
                axis=1,
            )
            # In scenario E2/E4 a sensor IS dropped (avail==0), so effective sensor-health
            # availability indicator reflects both impaired active channels and dropped count.
            eff_health = np.where(avail[:, 0] < 0.5, 0.0, np.where(avail[:, 2] < 0.5, 0.0, min_health))
            scen_data[sc] = {
                "raw_probs": ens_p,
                "ood_dist": ood_scores,
                "min_active_health": min_health.astype(np.float64),
                "avail_min_health": np.minimum(min_health, eff_health).astype(np.float64),
            }

        fold_records.append(
            {
                "fold": f_id,
                "y": y_va,
                "y_idx": y_va_idx,
                "run_ids": rids_va,
                "scenarios": scen_data,
            }
        )

    # Nested leave-one-fold-out temperature calibration on DEV validation folds
    fold_temperatures: dict[int, float] = {}
    for idx_k, rec_k in enumerate(fold_records):
        other_probs = np.vstack(
            [
                fold_records[j]["scenarios"][sc]["raw_probs"]
                for j in range(len(fold_records))
                if j != idx_k
                for sc in scenarios
            ]
        )
        other_y = np.concatenate(
            [
                fold_records[j]["y_idx"]
                for j in range(len(fold_records))
                if j != idx_k
                for _sc in scenarios
            ]
        )
        t_k = fit_temperature(other_probs, other_y)
        fold_temperatures[rec_k["fold"]] = round(t_k, 6)
        for sc in scenarios:
            rec_k["scenarios"][sc]["cal_probs"] = apply_temperature(
                rec_k["scenarios"][sc]["raw_probs"], t_k
            )

    all_probs_for_deploy = np.vstack(
        [rec["scenarios"][sc]["raw_probs"] for rec in fold_records for sc in scenarios]
    )
    all_y_for_deploy = np.concatenate(
        [rec["y_idx"] for rec in fold_records for _sc in scenarios]
    )
    deploy_temperature = round(fit_temperature(all_probs_for_deploy, all_y_for_deploy), 6)

    def _collect(sc_list: tuple[str, ...]) -> dict[str, Any]:
        y_list = [y for rec in fold_records for _sc in sc_list for y in rec["y"]]
        rids = np.array(
            [r for rec in fold_records for _sc in sc_list for r in rec["run_ids"]],
            dtype=object,
        )
        raw_p = np.vstack([rec["scenarios"][sc]["raw_probs"] for rec in fold_records for sc in sc_list])
        cal_p = np.vstack([rec["scenarios"][sc]["cal_probs"] for rec in fold_records for sc in sc_list])
        ood = np.concatenate([rec["scenarios"][sc]["ood_dist"] for rec in fold_records for sc in sc_list])
        s_active = np.concatenate(
            [rec["scenarios"][sc]["min_active_health"] for rec in fold_records for sc in sc_list]
        )
        s_avail = np.concatenate(
            [rec["scenarios"][sc]["avail_min_health"] for rec in fold_records for sc in sc_list]
        )
        y_pred_raw = [DEFAULT_LABELS[int(i)] for i in np.argmax(raw_p, axis=1)]
        y_pred_cal = [DEFAULT_LABELS[int(i)] for i in np.argmax(cal_p, axis=1)]
        conf_cal = np.max(cal_p, axis=1)
        is_err = (np.asarray(y_list, dtype=object) != np.asarray(y_pred_cal, dtype=object)).astype(
            np.int64
        )
        return {
            "y": y_list,
            "run_ids": rids,
            "raw_probs": raw_p,
            "cal_probs": cal_p,
            "y_pred_raw": y_pred_raw,
            "y_pred_cal": y_pred_cal,
            "conf_cal": conf_cal,
            "ood": ood,
            "min_active_health": s_active,
            "avail_min_health": s_avail,
            "is_err": is_err,
        }

    e1_pool = _collect(("E1",))
    e1_e4_pool = _collect(scenarios)

    # Compute error-prediction AUROC + 1,000-rep run-cluster CIs
    conf_auroc_e1 = error_auroc_with_run_cluster_ci(
        e1_pool["is_err"], 1.0 - e1_pool["conf_cal"], e1_pool["run_ids"], n_boot=n_boot, seed=301
    )
    ood_auroc_e1 = error_auroc_with_run_cluster_ci(
        e1_pool["is_err"], e1_pool["ood"], e1_pool["run_ids"], n_boot=n_boot, seed=302
    )
    conf_auroc_all = error_auroc_with_run_cluster_ci(
        e1_e4_pool["is_err"],
        1.0 - e1_e4_pool["conf_cal"],
        e1_e4_pool["run_ids"],
        n_boot=n_boot,
        seed=303,
    )
    ood_auroc_all = error_auroc_with_run_cluster_ci(
        e1_e4_pool["is_err"], e1_e4_pool["ood"], e1_e4_pool["run_ids"], n_boot=n_boot, seed=304
    )

    # Adoption rule: adopt only rule whose run-cluster CI strictly excludes 0.5 (ci95_low > 0.5)
    adopt_conf = bool(conf_auroc_all["excludes_0_5"])
    adopt_ood = bool(ood_auroc_all["excludes_0_5"])
    adopted_rules = ["sensor_health"]
    if adopt_conf:
        adopted_rules.append("confidence")
    if adopt_ood:
        adopted_rules.append("mahalanobis_ood")
    negative_notes: list[str] = []
    if not adopt_conf:
        negative_notes.append(
            "NEGATIVE RESULT: Calibrated confidence error-prediction AUROC 95% run-cluster CI "
            f"[{conf_auroc_all['ci95_low']}, {conf_auroc_all['ci95_high']}] overlaps 0.5 "
            "(E1-E4) -> NOT adopted for abstention."
        )
    if not adopt_ood:
        negative_notes.append(
            "NEGATIVE RESULT: Mahalanobis OOD error-prediction AUROC 95% run-cluster CI "
            f"[{ood_auroc_all['ci95_low']}, {ood_auroc_all['ci95_high']}] overlaps 0.5 "
            "(E1-E4) -> NOT adopted for abstention."
        )
    abstention_policy_mode = (
        "sensor_health_only" if not (adopt_conf or adopt_ood) else "+".join(adopted_rules)
    )

    # Risk-coverage curves on pooled E1-E4 vs 1,000-draw random abstention
    cov_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
    rc_conf = _sample_curve_at_grid(
        e1_e4_pool["y"], e1_e4_pool["cal_probs"], e1_e4_pool["conf_cal"], cov_grid
    )
    rc_ood = _sample_curve_at_grid(
        e1_e4_pool["y"], e1_e4_pool["cal_probs"], -e1_e4_pool["ood"], cov_grid
    )
    rc_health = _sample_curve_at_grid(
        e1_e4_pool["y"], e1_e4_pool["cal_probs"], e1_e4_pool["min_active_health"], cov_grid
    )
    rc_rand = _random_abstention_curve(
        e1_e4_pool["y"],
        e1_e4_pool["y_pred_cal"],
        cov_grid,
        n_draws=n_random_draws,
        seed=404,
    )
    raw_rc_points = risk_coverage_curve(
        e1_e4_pool["y"],
        e1_e4_pool["cal_probs"],
        confidence=e1_e4_pool["conf_cal"],
        n_thresholds=20,
    )

    # Choose thresholds on validation folds for target coverage (0.75)
    # Using min_active_health and confidence quantiles nested on DEV validation folds
    conf_thr_deploy = round(float(np.quantile(e1_e4_pool["conf_cal"], 1.0 - target_coverage)), 6)
    ood_thr_deploy = round(float(np.quantile(e1_e4_pool["ood"], target_coverage)), 6)
    health_thr_deploy = 0.55  # Aligned with Signal DNA fault decision boundary & recovery gate
    if abstention_policy_mode == "sensor_health_only":
        abstain_mask = e1_e4_pool["avail_min_health"] < health_thr_deploy
    else:
        abstain_mask = np.zeros(len(e1_e4_pool["y"]), dtype=bool)
        abstain_mask |= e1_e4_pool["avail_min_health"] < health_thr_deploy
        if adopt_conf:
            abstain_mask |= e1_e4_pool["conf_cal"] < conf_thr_deploy
        if adopt_ood:
            abstain_mask |= e1_e4_pool["ood"] > ood_thr_deploy

    out_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "selection_criterion": search_doc["selection_criterion"],
        "winning_trial_id": int(w["trial_id"]),
        "winning_config_hash": cfg.config_hash(),
        "winning_config": {
            "dropout_p": cfg.dropout_p,
            "emb_dim": cfg.emb_dim,
            "weight_decay": cfg.weight_decay,
            "lr": cfg.lr,
            "ridge_alpha": cfg.ridge_alpha,
        },
        "seeds": list(seeds),
        "nested_fold_temperatures": fold_temperatures,
        "deploy_temperature": deploy_temperature,
        "metrics_summary": {
            "E1_clean": {
                "n_samples": len(e1_pool["y"]),
                "uncalibrated_ece": round(float(ece(e1_pool["y"], e1_pool["raw_probs"])), 6),
                "calibrated_ece": round(float(ece(e1_pool["y"], e1_pool["cal_probs"])), 6),
                "uncalibrated_brier": round(float(brier(e1_pool["y"], e1_pool["raw_probs"])), 6),
                "calibrated_brier": round(float(brier(e1_pool["y"], e1_pool["cal_probs"])), 6),
                "balanced_accuracy": round(
                    _safe_balanced_accuracy(e1_pool["y"], e1_pool["y_pred_cal"]), 6
                ),
                "macro_f1": round(macro_f1(e1_pool["y"], e1_pool["y_pred_cal"], labels=DEFAULT_LABELS), 6),
                "confidence_error_auroc": conf_auroc_e1,
                "mahalanobis_ood_error_auroc": ood_auroc_e1,
            },
            "E1_E4_pooled": {
                "n_samples": len(e1_e4_pool["y"]),
                "uncalibrated_ece": round(float(ece(e1_e4_pool["y"], e1_e4_pool["raw_probs"])), 6),
                "calibrated_ece": round(float(ece(e1_e4_pool["y"], e1_e4_pool["cal_probs"])), 6),
                "uncalibrated_brier": round(float(brier(e1_e4_pool["y"], e1_e4_pool["raw_probs"])), 6),
                "calibrated_brier": round(float(brier(e1_e4_pool["y"], e1_e4_pool["cal_probs"])), 6),
                "balanced_accuracy": round(
                    _safe_balanced_accuracy(e1_e4_pool["y"], e1_e4_pool["y_pred_cal"]), 6
                ),
                "macro_f1": round(
                    macro_f1(e1_e4_pool["y"], e1_e4_pool["y_pred_cal"], labels=DEFAULT_LABELS), 6
                ),
                "confidence_error_auroc": conf_auroc_all,
                "mahalanobis_ood_error_auroc": ood_auroc_all,
            },
        },
        "abstention_policy": {
            "target_coverage": target_coverage,
            "mode": abstention_policy_mode,
            "adopted_rules": adopted_rules,
            "adopt_confidence": adopt_conf,
            "adopt_mahalanobis_ood": adopt_ood,
            "thresholds": {
                "sensor_health_min": health_thr_deploy,
                "confidence_tau_for_target_cov": conf_thr_deploy,
                "mahalanobis_ood_max_for_target_cov": ood_thr_deploy,
            },
            "e1_e4_adopted_coverage": round(coverage(abstain_mask), 6),
            "e1_e4_adopted_selective_risk": round(
                selective_risk(e1_e4_pool["y"], e1_e4_pool["y_pred_cal"], abstain_mask), 6
            ),
            "negative_results": negative_notes,
        },
        "risk_coverage_e1_e4": {
            "confidence_curve": rc_conf,
            "mahalanobis_ood_curve": rc_ood,
            "sensor_health_curve": rc_health,
            "random_1000_draws": rc_rand,
            "raw_confidence_points": [[float(c), float(r)] for c, r in raw_rc_points],
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D4 Final Model + Trust evaluation on DEV.")
    parser.add_argument("--target-coverage", type=float, default=0.75)
    args = parser.parse_args()
    res = run_final_model_and_trust(target_coverage=args.target_coverage)
    print(json.dumps({k: v for k, v in res.items() if k != "risk_coverage_e1_e4"}, indent=2))


if __name__ == "__main__":
    main()
