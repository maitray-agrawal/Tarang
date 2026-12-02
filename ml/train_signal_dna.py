"""Train & evaluate Signal DNA strictly on DEV runs (TRAIN fit -> VAL fold eval)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ingestion.loaders import (  # noqa: E402
    load_mtc_df,
    load_wav_window,
    resolve_run_files,
    stream_acc_windows,
)
from app.schemas import FailureType  # noqa: E402
from app.sensor_intelligence.signal_dna import (  # noqa: E402
    SIGNAL_DNA_CLASSES,
    ModalityReferenceStats,
    SignalDNAModel,
    apply_calibrator,
    binary_ece,
    extract_signal_dna_features,
    feature_names_for_modality,
    fit_reliability_calibrator,
)
from ml.fault_injector import (  # noqa: E402
    POWER_FAULT_TYPES,
    corrupt_1d_array,
    corrupt_power_mtc_window,
)

FAULT_TYPES: tuple[FailureType, ...] = (
    FailureType.DROPOUT,
    FailureType.INTERMITTENT,
    FailureType.NOISE,
    FailureType.DRIFT,
    FailureType.SATURATION,
    FailureType.FLATLINE,
    FailureType.STALE,
)
FAULTS_BY_MODALITY: dict[str, tuple[FailureType, ...]] = {
    "vibration": FAULT_TYPES,
    "acoustic": FAULT_TYPES,
    "power": POWER_FAULT_TYPES,
}
TRAIN_SEVERITIES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
CURVE_SEVERITIES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _downsample_stride(arr: np.ndarray, target_len: int = 1024) -> np.ndarray:
    """Keep high-resolution waveform segment cleanly capped at `target_len` samples."""
    if arr.size <= target_len:
        return np.asarray(arr, dtype=np.float64)
    step = max(1, arr.size // target_len)
    return np.asarray(arr[::step][:target_len], dtype=np.float64)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Compute two-sided Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return [0.0, 1.0]
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _clopper_pearson_bounds(k: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    """Compute exact two-sided Clopper-Pearson 95% CI and one-sided 95% upper bound."""
    if n <= 0:
        return {"two_sided_ci95": [0.0, 1.0], "one_sided_95_upper_bound": 1.0}
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    upper_one = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return {
        "two_sided_ci95": [round(lo, 6), round(hi, 6)],
        "one_sided_95_upper_bound": round(upper_one, 6),
    }


def load_dev_raw_windows(
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    data_dir: Path = REPO_ROOT / "data" / "processed",
    config: str = "imi_vm20i",
    max_windows_per_run: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Load clean DEV raw window slices strictly for runs in `fold_population_run_ids`."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    feat_df = pd.read_parquet(data_dir / f"features_{config}.parquet")
    dev_pool = set(splits["fold_population_run_ids"])
    dev_df = feat_df[feat_df["split"].isin(["train", "val"])].copy()

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rid, grp in dev_df.groupby("run_id", sort=True):
        run_id = str(rid)
        if run_id not in dev_pool:
            raise ValueError(f"Non-DEV run encountered: {run_id!r}")
        grp = grp.sort_values("t_start_s").reset_index(drop=True)
        # Prioritize keeping natural MTConnect gap windows plus evenly spaced coverage
        gap_idx = set(grp.index[grp["pwr_sample_count"] == 0].tolist())
        step = max(1, len(grp) // max_windows_per_run)
        uniform_idx = set(range(0, len(grp), step))
        chosen_idx = sorted((uniform_idx | gap_idx))[: max_windows_per_run + len(gap_idx)]
        sub = grp.iloc[chosen_idx]

        rdir = raw_root / config / run_id
        files = resolve_run_files(rdir)
        bounds = [(float(r.t_start_s), float(r.t_end_s)) for r in sub.itertuples()]
        vib_slices = stream_acc_windows(files["acc"], bounds)
        s0_path = next((p for p in files["wavs"] if "_s0" in p.name), files["wavs"][0])
        mtc_df = load_mtc_df(files["mtc"])

        for pos, row in enumerate(sub.itertuples()):
            t0, t1 = float(row.t_start_s), float(row.t_end_s)
            vib_1d = _downsample_stride(vib_slices[pos][:, 0], target_len=1024)
            aco_arr, _ = load_wav_window(s0_path, t0, t1)
            aco_1d = _downsample_stride(aco_arr, target_len=1024)

            mtc_sub = mtc_df[(mtc_df["time"] >= t0) & (mtc_df["time"] <= t1)]
            valid_mask = pd.to_numeric(mtc_sub["watt"], errors="coerce").notna()
            direct_w = pd.to_numeric(mtc_sub.loc[valid_mask, "watt"], errors="coerce")
            direct_t = mtc_sub.loc[valid_mask, "time"].to_numpy(dtype=np.float64)
            prior_mask = (mtc_df["time"] < t0) & pd.to_numeric(mtc_df["watt"], errors="coerce").notna()
            prior_t = mtc_df.loc[prior_mask, "time"].to_numpy(dtype=np.float64)
            last_prior_s = float(prior_t[-1]) if prior_t.size else None
            nat_gap = len(direct_w) == 0
            if not direct_w.empty:
                pwr_arr = direct_w.to_numpy(dtype=np.float64)
            else:
                prior = pd.to_numeric(
                    mtc_df.loc[mtc_df["time"] < t0, "watt"], errors="coerce"
                ).dropna()
                hold = float(prior.iloc[-1]) if not prior.empty else 1800.0
                pwr_arr = np.full(4, hold, dtype=np.float64)

            by_run[run_id].append(
                {
                    "run_id": run_id,
                    "window_id": str(row.window_id),
                    "split": str(row.split),
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "mtc_df": mtc_df,
                    "power_sample_times": direct_t,
                    "power_last_prior_s": last_prior_s,
                    "pwr_sample_count": float(row.pwr_sample_count),
                    "pwr_gap_ratio": float(row.pwr_gap_ratio),
                    "signals": {
                        "vibration": vib_1d,
                        "acoustic": aco_1d,
                        "power": pwr_arr,
                    },
                    "natural_mtc_gap": bool(nat_gap),
                }
            )
    return dict(by_run)


def load_dev_32pt_signal_store_windows(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    config: str = "imi_vm20i",
) -> dict[str, list[dict[str, Any]]]:
    """Load DEV-only 32-pt UI signal_store + power timing features for replay Signal DNA."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    dev_pool = set(splits["fold_population_run_ids"])
    sig_df = pd.read_parquet(data_dir / f"signal_store_{config}.parquet")
    feat_df = pd.read_parquet(
        data_dir / f"features_{config}.parquet",
        columns=["window_id", "pwr_sample_count", "pwr_gap_ratio"],
    )
    feat_lookup = feat_df.set_index("window_id").to_dict(orient="index")
    dev_df = sig_df[sig_df["split"].isin(["train", "val"])].copy()

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rid, grp in dev_df.groupby("run_id", sort=True):
        run_id = str(rid)
        if run_id not in dev_pool:
            raise ValueError(f"Non-DEV run encountered: {run_id!r}")
        for row in grp.sort_values(["seq", "t_start_s"]).itertuples():
            f_info = feat_lookup.get(str(row.window_id), {})
            by_run[run_id].append(
                {
                    "run_id": run_id,
                    "window_id": str(row.window_id),
                    "split": str(row.split),
                    "t_start_s": float(row.t_start_s),
                    "t_end_s": float(row.t_end_s),
                    "mtc_df": None,
                    "pwr_sample_count": float(f_info.get("pwr_sample_count", 7.0)),
                    "pwr_gap_ratio": float(f_info.get("pwr_gap_ratio", 0.0)),
                    "signals": {
                        "vibration": np.asarray(json.loads(row.vibration_json), dtype=np.float64),
                        "acoustic": np.asarray(json.loads(row.acoustic_json), dtype=np.float64),
                        "power": np.asarray(json.loads(row.power_json), dtype=np.float64),
                    },
                    "natural_mtc_gap": bool(row.natural_mtc_gap),
                }
            )
    return dict(by_run)


def _vectorize(feats: dict[str, float], modality: str) -> np.ndarray:
    cols = feature_names_for_modality(modality)
    return np.array([float(feats[k]) for k in cols], dtype=np.float64)


def _build_reference_stats(
    run_windows: dict[str, list[dict[str, Any]]], train_runs: set[str]
) -> dict[str, ModalityReferenceStats]:
    """Fit healthy reference stats strictly on clean windows from `train_runs`."""
    buckets: dict[str, list[np.ndarray]] = {"vibration": [], "acoustic": [], "power": []}
    for rid in sorted(train_runs):
        for w in run_windows.get(rid, []):
            for mod in ("vibration", "acoustic", "power"):
                buckets[mod].append(w["signals"][mod])
    return {mod: ModalityReferenceStats.fit_from_arrays(arrs) for mod, arrs in buckets.items()}


def _power_meta_from_replay(
    *,
    base_cnt: float,
    base_gap: float,
    fault_type: FailureType | None,
    severity: float,
    nat_gap: bool,
    miss_r: float,
    t0: float,
    t1: float,
) -> dict[str, Any]:
    """Compute power timing metadata cleanly in 32-pt replay domain matching runtime."""
    if fault_type is None or fault_type == FailureType.NONE:
        return {
            "natural_mtc_gap": nat_gap,
            "is_injected_fault": False,
            "injected_missing_ratio": 0.0,
            "t_start_s": t0,
            "t_end_s": t1,
            "pwr_sample_count": base_cnt,
            "pwr_gap_ratio": base_gap,
        }
    cnt = base_cnt
    gap = base_gap
    extra: dict[str, Any] = {}
    if fault_type == FailureType.DROPOUT:
        cnt = 0.0
        gap = 1.0
        extra["pwr_time_since_last_sample_s"] = 5.0
        extra["pwr_sample_jitter_s"] = 0.0
    elif fault_type == FailureType.STALE:
        cnt = 0.0 if severity >= 0.45 else max(1.0, round(base_cnt * (1.0 - 0.7 * severity)))
        gap = float(np.clip(1.0 - cnt / 6.86, 0.0, 1.0))
        extra["pwr_time_since_last_sample_s"] = round(0.55 + 2.0 * severity, 4)
        extra["pwr_sample_jitter_s"] = 0.0
    elif fault_type == FailureType.INTERMITTENT:
        cnt = max(0.0, round(base_cnt * max(0.05, 1.0 - 0.85 * severity)))
        gap = float(np.clip(1.0 - cnt / 6.86, 0.0, 1.0))
        extra["pwr_time_since_last_sample_s"] = round(0.15 + 0.65 * severity, 4)
        extra["pwr_sample_jitter_s"] = round(0.08 + 0.25 * severity, 4)
    return {
        "natural_mtc_gap": nat_gap,
        "is_injected_fault": True,
        "injected_missing_ratio": miss_r,
        "t_start_s": t0,
        "t_end_s": t1,
        "pwr_sample_count": cnt,
        "pwr_gap_ratio": gap,
        **extra,
    }


def _build_examples(
    run_windows: dict[str, list[dict[str, Any]]],
    target_runs: set[str],
    ref_stats: dict[str, ModalityReferenceStats],
    *,
    severities: tuple[float, ...],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
    """Build per-modality clean + raw-injected Signal DNA matrices for `target_runs`."""
    rng = np.random.default_rng(seed)
    X_buckets: dict[str, list[np.ndarray]] = {"vibration": [], "acoustic": [], "power": []}
    y_buckets: dict[str, list[str]] = {"vibration": [], "acoustic": [], "power": []}
    m_buckets: dict[str, list[dict[str, Any]]] = {"vibration": [], "acoustic": [], "power": []}

    for rid in sorted(target_runs):
        for w in run_windows.get(rid, []):
            nat_gap = bool(w["natural_mtc_gap"])
            t0, t1 = float(w["t_start_s"]), float(w["t_end_s"])
            mtc_df = w.get("mtc_df")
            base_cnt = float(w.get("pwr_sample_count", 0.0 if nat_gap else 7.0))
            base_gap = float(w.get("pwr_gap_ratio", 1.0 if nat_gap else 0.0))

            for mod in ("vibration", "acoustic", "power"):
                clean_sig = w["signals"][mod]
                is_gap_pwr = bool(mod == "power" and nat_gap)
                if mod == "power" and mtc_df is not None:
                    clean_meta: dict[str, Any] = {
                        "natural_mtc_gap": is_gap_pwr,
                        "is_injected_fault": False,
                        "injected_missing_ratio": 0.0,
                        "t_start_s": t0,
                        "t_end_s": t1,
                        "sample_times": w.get("power_sample_times"),
                        "last_prior_sample_s": w.get("power_last_prior_s"),
                    }
                elif mod == "power":
                    clean_meta = _power_meta_from_replay(
                        base_cnt=base_cnt,
                        base_gap=base_gap,
                        fault_type=None,
                        severity=0.0,
                        nat_gap=is_gap_pwr,
                        miss_r=0.0,
                        t0=t0,
                        t1=t1,
                    )
                else:
                    clean_meta = {
                        "natural_mtc_gap": False,
                        "is_injected_fault": False,
                        "injected_missing_ratio": 0.0,
                    }

                feats_clean = extract_signal_dna_features(
                    clean_sig, ref_stats=ref_stats[mod], meta=clean_meta, modality=mod
                )
                X_buckets[mod].append(_vectorize(feats_clean, mod))
                y_buckets[mod].append(FailureType.NONE.value)
                m_buckets[mod].append(
                    {
                        "run_id": rid,
                        "modality": mod,
                        "severity": 0.0,
                        "natural_mtc_gap": is_gap_pwr,
                        "is_injected_fault": False,
                    }
                )

                for f_type in FAULTS_BY_MODALITY[mod]:
                    for sev in severities:
                        if mod == "power" and mtc_df is not None:
                            corr_df, p_meta = corrupt_power_mtc_window(
                                mtc_df, t0, t1, fault_type=f_type, severity=sev, rng=rng
                            )
                            sub = corr_df[(corr_df["time"] >= t0) & (corr_df["time"] <= t1)]
                            valid_mask = pd.to_numeric(sub["watt"], errors="coerce").notna()
                            sig_corr = (
                                pd.to_numeric(sub.loc[valid_mask, "watt"], errors="coerce")
                                .to_numpy(dtype=np.float64)
                                if valid_mask.any()
                                else np.empty(0)
                            )
                            corr_t = (
                                sub.loc[valid_mask, "time"].to_numpy(dtype=np.float64)
                                if valid_mask.any()
                                else np.empty(0)
                            )
                            prior_c = (
                                (corr_df["time"] < t0)
                                & pd.to_numeric(corr_df["watt"], errors="coerce").notna()
                            )
                            prior_ct = corr_df.loc[prior_c, "time"].to_numpy(dtype=np.float64)
                            inj_meta: dict[str, Any] = {
                                "natural_mtc_gap": nat_gap,
                                "is_injected_fault": True,
                                "injected_missing_ratio": p_meta["injected_missing_ratio"],
                                "t_start_s": t0,
                                "t_end_s": t1,
                                "sample_times": corr_t,
                                "last_prior_sample_s": (
                                    float(prior_ct[-1]) if prior_ct.size else None
                                ),
                            }
                        elif mod == "power":
                            sig_corr, miss_r = corrupt_1d_array(
                                clean_sig, fault_type=f_type, severity=sev, rng=rng
                            )
                            inj_meta = _power_meta_from_replay(
                                base_cnt=base_cnt,
                                base_gap=base_gap,
                                fault_type=f_type,
                                severity=sev,
                                nat_gap=False,
                                miss_r=miss_r,
                                t0=t0,
                                t1=t1,
                            )
                        else:
                            rail = (
                                0.99 * (1.0 - 0.5 * sev)
                                if (mod == "acoustic" and f_type == FailureType.SATURATION)
                                else None
                            )
                            sig_corr, miss_r = corrupt_1d_array(
                                clean_sig,
                                fault_type=f_type,
                                severity=sev,
                                rng=rng,
                                rail_abs=rail,
                            )
                            inj_meta = {
                                "natural_mtc_gap": False,
                                "is_injected_fault": True,
                                "injected_missing_ratio": miss_r,
                            }

                        feats_inj = extract_signal_dna_features(
                            sig_corr, ref_stats=ref_stats[mod], meta=inj_meta, modality=mod
                        )
                        X_buckets[mod].append(_vectorize(feats_inj, mod))
                        y_buckets[mod].append(f_type.value)
                        m_buckets[mod].append(
                            {
                                "run_id": rid,
                                "modality": mod,
                                "severity": sev,
                                "natural_mtc_gap": is_gap_pwr,
                                "is_injected_fault": True,
                            }
                        )

    X_out = {m: np.vstack(rows) for m, rows in X_buckets.items() if rows}
    return X_out, y_buckets, m_buckets


def _apply_oof_threshold_decisions(
    *,
    cal_probs: np.ndarray,
    probs: np.ndarray,
    cls_list: list[str],
    meta_list: list[dict[str, Any]],
    X_mod: np.ndarray,
    modality: str,
    threshold: float,
) -> tuple[list[str], list[float]]:
    """Convert calibrated P(healthy) + multi-class fault probabilities into discrete flags."""
    miss_col = feature_names_for_modality(modality).index("missing_ratio")
    non_none_indices = [
        i for i, cname in enumerate(cls_list) if cname != FailureType.NONE.value
    ]
    preds: list[str] = []
    rels: list[float] = []
    for idx, m in enumerate(meta_list):
        if (
            modality == "power"
            and m["natural_mtc_gap"]
            and not m["is_injected_fault"]
        ):
            preds.append(FailureType.NONE.value)
            rels.append(round(float(np.clip(cal_probs[idx], 0.0, 1.0)), 4))
            continue

        rel = float(np.clip(cal_probs[idx], 0.0, 1.0))
        if float(X_mod[idx, miss_col]) >= 0.99:
            preds.append(FailureType.DROPOUT.value)
            rels.append(0.0)
        elif rel < threshold and non_none_indices:
            sub_p = probs[idx, non_none_indices]
            p_type = cls_list[non_none_indices[int(np.argmax(sub_p))]]
            preds.append(p_type)
            rels.append(0.0 if p_type == FailureType.DROPOUT.value else round(rel, 4))
        else:
            preds.append(FailureType.NONE.value)
            rels.append(round(rel, 4))
    return preds, rels


def train_and_evaluate_signal_dna(
    *,
    run_windows: dict[str, list[dict[str, Any]]],
    splits: dict[str, Any],
    report_path: Path = REPO_ROOT / "artifacts" / "signal_dna_report.json",
    model_path: Path = REPO_ROOT / "artifacts" / "models" / "signal_dna.joblib",
    seed: int = 42,
    target_clean_fpr: float = 0.045,
) -> dict[str, Any]:
    """Train per-modality Signal DNA on TRAIN folds, calibrate P(healthy) on VAL folds."""
    folds = splits["group_k_folds"]
    modalities = ("vibration", "acoustic", "power")

    raw_oof_records: dict[str, list[dict[str, Any]]] = {m: [] for m in modalities}
    for fold in folds:
        fid = int(fold["fold"])
        tr_runs = set(fold["train_runs"])
        va_runs = set(fold["val_runs"])
        active_va = va_runs & set(run_windows.keys())
        if not active_va:
            continue

        ref_fold = _build_reference_stats(run_windows, tr_runs)
        X_tr_by_mod, y_tr_by_mod, _ = _build_examples(
            run_windows,
            tr_runs,
            ref_fold,
            severities=TRAIN_SEVERITIES,
            seed=seed + fid,
        )
        X_va_by_mod, y_va_by_mod, meta_va_by_mod = _build_examples(
            run_windows,
            active_va,
            ref_fold,
            severities=CURVE_SEVERITIES[1:],
            seed=seed + 100 + fid,
        )
        fold_model = SignalDNAModel.fit(
            X_by_mod=X_tr_by_mod,
            y_by_mod=y_tr_by_mod,
            ref_stats_by_mod=ref_fold,
            seed=seed,
        )
        for mod in modalities:
            p_none, probs, cls_list = fold_model.raw_p_healthy(mod, X_va_by_mod[mod])
            raw_oof_records[mod].append(
                {
                    "fold": fid,
                    "X_va": X_va_by_mod[mod],
                    "y_va": y_va_by_mod[mod],
                    "meta_va": meta_va_by_mod[mod],
                    "raw_p_none": p_none,
                    "probs": probs,
                    "cls_list": cls_list,
                }
            )

    oof_true: list[str] = []
    oof_pred: list[str] = []
    oof_rel: list[float] = []
    oof_raw_rel: list[float] = []
    oof_meta: list[dict[str, Any]] = []
    per_mod_cal_info: dict[str, dict[str, Any]] = {}
    final_calibrators: dict[str, Any] = {}
    final_cal_methods: dict[str, str] = {}
    final_thresholds: dict[str, float] = {}

    for mod in modalities:
        recs = raw_oof_records[mod]
        all_raw_m = np.concatenate([r["raw_p_none"] for r in recs])
        all_y_m = [y for r in recs for y in r["y_va"]]
        all_healthy_m = np.array(
            [1 if y == FailureType.NONE.value else 0 for y in all_y_m], dtype=np.int64
        )
        mod_cal_preds: list[float] = []
        mod_raw_preds: list[float] = []
        mod_true_m: list[str] = []
        mod_pred_m: list[str] = []
        mod_meta_m: list[dict[str, Any]] = []
        fold_thresholds: list[float] = []
        fold_methods: list[str] = []

        # Cross-validated leave-one-fold-out calibration & <=5% FPR threshold evaluation
        for i, rec in enumerate(recs):
            if len(recs) >= 2:
                other_raw = np.concatenate([r["raw_p_none"] for j, r in enumerate(recs) if j != i])
                other_y = np.concatenate(
                    [
                        np.array(
                            [1 if y == FailureType.NONE.value else 0 for y in r["y_va"]],
                            dtype=np.int64,
                        )
                        for j, r in enumerate(recs)
                        if j != i
                    ]
                )
            else:
                other_raw = rec["raw_p_none"]
                other_y = np.array(
                    [1 if y == FailureType.NONE.value else 0 for y in rec["y_va"]], dtype=np.int64
                )

            cal_i, meth_i, thr_i, _ = fit_reliability_calibrator(
                other_raw, other_y, method="auto", max_clean_fpr=target_clean_fpr
            )
            fold_thresholds.append(float(thr_i))
            fold_methods.append(meth_i)
            cal_probs_i = apply_calibrator(cal_i, meth_i, rec["raw_p_none"])
            preds_i, rels_i = _apply_oof_threshold_decisions(
                cal_probs=cal_probs_i,
                probs=rec["probs"],
                cls_list=rec["cls_list"],
                meta_list=rec["meta_va"],
                X_mod=rec["X_va"],
                modality=mod,
                threshold=thr_i,
            )
            mod_true_m.extend(rec["y_va"])
            mod_pred_m.extend(preds_i)
            mod_cal_preds.extend(rels_i)
            mod_raw_preds.extend([float(v) for v in rec["raw_p_none"]])
            mod_meta_m.extend(rec["meta_va"])

        oof_true.extend(mod_true_m)
        oof_pred.extend(mod_pred_m)
        oof_rel.extend(mod_cal_preds)
        oof_raw_rel.extend(mod_raw_preds)
        oof_meta.extend(mod_meta_m)

        # Fit full validation-OOF calibrator + threshold for promoted model
        full_cal, full_meth, full_thr, ece_diag = fit_reliability_calibrator(
            all_raw_m, all_healthy_m, method="auto", max_clean_fpr=target_clean_fpr
        )
        final_calibrators[mod] = full_cal
        final_cal_methods[mod] = full_meth
        final_thresholds[mod] = full_thr

        # Compute OOF fault detection recall at the calibrated operating threshold
        fault_idx = [j for j, m in enumerate(mod_meta_m) if m["is_injected_fault"]]
        fault_det = [j for j in fault_idx if mod_pred_m[j] != FailureType.NONE.value]
        n_f = len(fault_idx)
        k_f = len(fault_det)
        per_mod_cal_info[mod] = {
            "calibrator_method": full_meth,
            "fold_calibrator_methods": fold_methods,
            "operating_threshold_p_healthy": round(full_thr, 6),
            "fold_thresholds_mean": round(float(np.mean(fold_thresholds)), 6),
            "fold_thresholds_std": round(
                float(np.std(fold_thresholds, ddof=1)) if len(fold_thresholds) > 1 else 0.0, 6
            ),
            "oof_raw_ece": round(binary_ece(all_healthy_m, np.asarray(mod_raw_preds)), 6),
            "oof_calibrated_ece": round(binary_ece(all_healthy_m, np.asarray(mod_cal_preds)), 6),
            "in_sample_val_ece_diag": ece_diag,
            "fault_count": n_f,
            "faults_detected_at_threshold": k_f,
            "fault_recall_at_threshold": round(k_f / max(1, n_f), 4),
            "fault_recall_wilson_ci95": _wilson_ci(k_f, n_f),
        }

    prec, rec, f1, sup = precision_recall_fscore_support(
        oof_true, oof_pred, labels=list(SIGNAL_DNA_CLASSES), zero_division=0
    )
    per_fault: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(SIGNAL_DNA_CLASSES):
        per_fault[cls_name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    # Quantify clean-window false-alarm rate overall & per modality with Wilson 95% CIs
    clean_indices = [i for i, m in enumerate(oof_meta) if not m["is_injected_fault"]]
    clean_flagged = [
        i for i in clean_indices if oof_pred[i] != FailureType.NONE.value
    ]
    n_clean = len(clean_indices)
    k_clean_fa = len(clean_flagged)
    per_mod_clean_fpr: dict[str, dict[str, Any]] = {}
    for mod_name in modalities:
        m_idx = [i for i in clean_indices if oof_meta[i]["modality"] == mod_name]
        m_fa = [i for i in m_idx if oof_pred[i] != FailureType.NONE.value]
        n_m = len(m_idx)
        k_m = len(m_fa)
        fpr_m = k_m / max(1, n_m)
        per_mod_clean_fpr[mod_name] = {
            "clean_count": n_m,
            "flagged_as_fault": k_m,
            "clean_recall": round(1.0 - fpr_m, 4) if n_m else 0.0,
            "false_alarm_rate": round(fpr_m, 4) if n_m else 0.0,
            "wilson_ci95": _wilson_ci(k_m, n_m),
            "operating_threshold": per_mod_cal_info[mod_name]["operating_threshold_p_healthy"],
            "fault_recall_at_threshold": per_mod_cal_info[mod_name]["fault_recall_at_threshold"],
            "fault_recall_wilson_ci95": per_mod_cal_info[mod_name]["fault_recall_wilson_ci95"],
        }

    clean_fpr = k_clean_fa / max(1, n_clean)
    clean_cp = _clopper_pearson_bounds(k_clean_fa, n_clean)
    all_fault_indices = [i for i, m in enumerate(oof_meta) if m["is_injected_fault"]]
    all_fault_det = [i for i in all_fault_indices if oof_pred[i] != FailureType.NONE.value]
    clean_window_false_alarm = {
        "clean_count": n_clean,
        "flagged_as_fault": k_clean_fa,
        "clean_recall": round(1.0 - clean_fpr, 4) if n_clean else 0.0,
        "false_alarm_rate": round(clean_fpr, 4) if n_clean else 0.0,
        "wilson_ci95": _wilson_ci(k_clean_fa, n_clean),
        "clopper_pearson_ci95": clean_cp["two_sided_ci95"],
        "overall_fault_recall_at_threshold": round(
            len(all_fault_det) / max(1, len(all_fault_indices)), 4
        ),
        "overall_fault_recall_wilson_ci95": _wilson_ci(
            len(all_fault_det), len(all_fault_indices)
        ),
        "per_modality": per_mod_clean_fpr,
    }

    # Reliability vs severity with bootstrap CIs & binary P(healthy) calibration ECE
    all_y_healthy = np.array(
        [0 if m["is_injected_fault"] else 1 for m in oof_meta], dtype=np.int64
    )
    all_rel_arr = np.asarray(oof_rel, dtype=np.float64)
    all_raw_arr = np.asarray(oof_raw_rel, dtype=np.float64)
    overall_raw_ece = binary_ece(all_y_healthy, all_raw_arr)
    overall_cal_ece = binary_ece(all_y_healthy, all_rel_arr)

    rng_boot = np.random.default_rng(seed)
    rel_curve: list[dict[str, Any]] = []
    all_sevs = [float(m["severity"]) for m in oof_meta]
    for sev in CURVE_SEVERITIES:
        idx_s = [i for i, m in enumerate(oof_meta) if abs(float(m["severity"]) - sev) < 1e-6]
        vals = np.asarray([oof_rel[i] for i in idx_s], dtype=np.float64)
        h_vals = np.asarray([all_y_healthy[i] for i in idx_s], dtype=np.float64)
        if vals.size:
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            if vals.size > 1:
                b_means = [
                    float(np.mean(vals[rng_boot.integers(0, vals.size, size=vals.size)]))
                    for _ in range(400)
                ]
                ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
            else:
                ci_lo, ci_hi = mean_v, mean_v
            obs_healthy_rate = float(np.mean(h_vals))
            k_h = int(np.sum(h_vals))
            rel_curve.append(
                {
                    "severity": float(sev),
                    "count": int(vals.size),
                    "mean_reliability": round(mean_v, 4),
                    "std_reliability": round(std_v, 4),
                    "ci95_low": round(max(0.0, ci_lo), 4),
                    "ci95_high": round(min(1.0, ci_hi), 4),
                    "median": round(float(np.median(vals)), 4),
                    "iqr_p25": round(float(np.percentile(vals, 25)), 4),
                    "iqr_p75": round(float(np.percentile(vals, 75)), 4),
                    "observed_healthy_rate": round(obs_healthy_rate, 4),
                    "observed_healthy_wilson_ci95": _wilson_ci(k_h, int(vals.size)),
                }
            )
        else:
            rel_curve.append(
                {
                    "severity": float(sev),
                    "count": 0,
                    "mean_reliability": 0.0,
                    "std_reliability": 0.0,
                    "ci95_low": 0.0,
                    "ci95_high": 0.0,
                    "median": 0.0,
                    "iqr_p25": 0.0,
                    "iqr_p75": 0.0,
                    "observed_healthy_rate": 0.0,
                    "observed_healthy_wilson_ci95": [0.0, 1.0],
                }
            )

    sp_r, sp_p = (
        spearmanr(-np.asarray(all_sevs), all_rel_arr) if oof_rel else (0.0, 1.0)
    )
    calibration_summary = {
        "reliability_definition": "Calibrated P(healthy | x, modality) fitted on validation folds",
        "overall_raw_ece": round(overall_raw_ece, 6),
        "overall_calibrated_ece": round(overall_cal_ece, 6),
        "per_modality": per_mod_cal_info,
        "spearman_r_neg_severity": round(float(0.0 if np.isnan(sp_r) else sp_r), 4),
        "spearman_p_value": round(float(1.0 if np.isnan(sp_p) else sp_p), 6),
        "clean_mean_reliability": rel_curve[0]["mean_reliability"],
        "clean_ci95": [rel_curve[0]["ci95_low"], rel_curve[0]["ci95_high"]],
    }

    # Natural MTConnect gaps: compute exact Clopper-Pearson confidence bounds (never claim 0% FPR)
    nat_gap_indices = [
        i
        for i, m in enumerate(oof_meta)
        if m["modality"] == "power" and m["natural_mtc_gap"] and not m["is_injected_fault"]
    ]
    nat_gap_flagged = [
        oof_pred[i] for i in nat_gap_indices if oof_pred[i] != FailureType.NONE.value
    ]
    n_gap = len(nat_gap_indices)
    k_gap = len(nat_gap_flagged)
    gap_cp = _clopper_pearson_bounds(k_gap, n_gap)
    gap_wilson = _wilson_ci(k_gap, n_gap)
    gap_warning = (
        f"Sample size n={n_gap} is too small to claim 0% true false-positive rate "
        f"(one-sided 95% upper bound={gap_cp['one_sided_95_upper_bound']:.4f}, "
        f"Clopper-Pearson 95% CI={gap_cp['two_sided_ci95']})."
        if n_gap < 59
        else None
    )

    # Fit final deployable SignalDNAModel base classifiers on outer TRAIN runs only
    # and attach validation-OOF calibrated thresholds/calibrators per modality.
    outer_train_runs = {e["run_id"] for e in splits["splits"]["train"]} & set(run_windows.keys())
    final_ref = _build_reference_stats(run_windows, outer_train_runs)
    X_fin_by_mod, y_fin_by_mod, _ = _build_examples(
        run_windows, outer_train_runs, final_ref, severities=TRAIN_SEVERITIES, seed=seed
    )
    final_model = SignalDNAModel.fit(
        X_by_mod=X_fin_by_mod,
        y_by_mod=y_fin_by_mod,
        ref_stats_by_mod=final_ref,
        calibrator_by_mod=final_calibrators,
        calibrator_method_by_mod=final_cal_methods,
        threshold_by_mod=final_thresholds,
        seed=seed,
    )
    final_model.save(model_path)

    try:
        rel_model_path = model_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_model_path = str(model_path)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "evaluation_pool": "DEV_5_group_folds_only",
        "calibration_protocol": "leave_one_val_fold_out_for_eval__full_dev_oof_for_promoted_model",
        "power_feature_schema": list(feature_names_for_modality("power")),
        "power_injected_fault_types": [ft.value for ft in POWER_FAULT_TYPES],
        "final_model_fit_runs": sorted(outer_train_runs),
        "model_path": rel_model_path,
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_fault_metrics": per_fault,
        "clean_window_false_alarm": clean_window_false_alarm,
        "reliability_vs_severity": rel_curve,
        "reliability_calibration_summary": calibration_summary,
        "natural_mtc_gap_check": {
            "natural_gap_windows_evaluated": n_gap,
            "flagged_as_fault_count": k_gap,
            "false_positive_rate": round(k_gap / max(1, n_gap), 6),
            "wilson_ci95": gap_wilson,
            "clopper_pearson_ci95": gap_cp["two_sided_ci95"],
            "one_sided_95_upper_bound": gap_cp["one_sided_95_upper_bound"],
            "sample_size_warning": gap_warning,
            "confirmed_not_flagged": k_gap == 0,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate Signal DNA on DEV runs only")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "data" / "raw" / "msm")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--config", default="imi_vm20i")
    parser.add_argument("--domain", choices=("raw", "replay_32pt"), default="raw")
    parser.add_argument(
        "--report-path", type=Path, default=REPO_ROOT / "artifacts" / "signal_dna_report.json"
    )
    parser.add_argument(
        "--model-path", type=Path, default=REPO_ROOT / "artifacts" / "models" / "signal_dna.joblib"
    )
    parser.add_argument("--max-windows-per-run", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    splits = json.loads((args.data_dir / "splits.json").read_text(encoding="utf-8"))
    if args.domain == "replay_32pt":
        run_windows = load_dev_32pt_signal_store_windows(
            data_dir=args.data_dir,
            config=args.config,
        )
    else:
        run_windows = load_dev_raw_windows(
            raw_root=args.raw_root,
            data_dir=args.data_dir,
            config=args.config,
            max_windows_per_run=args.max_windows_per_run,
        )
    rep = train_and_evaluate_signal_dna(
        run_windows=run_windows,
        splits=splits,
        report_path=args.report_path,
        model_path=args.model_path,
        seed=args.seed,
    )
    rep["signal_domain"] = args.domain
    rep["model_size_bytes"] = args.model_path.stat().st_size
    args.report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
