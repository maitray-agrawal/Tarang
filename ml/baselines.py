"""DEV-only baseline benchmark runner across 5 group folds and 5 random seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.metrics import (  # noqa: E402
    DEFAULT_LABELS,
    brier,
    coverage,
    ece,
    macro_f1,
    pr_auc,
    retention,
    selective_risk,
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
PHYSICAL_MODS: tuple[str, ...] = ("vibration", "acoustic", "power")
BASELINE_METHODS: tuple[str, ...] = (
    "B1_vibration",
    "B1_acoustic",
    "B1_power",
    "B2_early_fusion",
    "B3_late_fusion",
    "B4_mask_aware",
)
MODEL_FAMILIES: tuple[str, ...] = ("hgb", "mlp")


def _build_estimator(family: str, seed: int) -> Any:
    """Create a small, regularized classifier for the requested family."""
    if family == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=80,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=12,
            random_state=seed,
        )
    if family == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.25,
            max_iter=350,
            tol=1e-3,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.15,
            random_state=seed,
        )
    raise ValueError(f"Unsupported baseline family: {family!r}")


def _align_probs(
    clf: Any, raw_probs: np.ndarray, labels: Sequence[str] = DEFAULT_LABELS
) -> np.ndarray:
    """Map fitted classifier probability columns onto canonical DEFAULT_LABELS order."""
    cls_to_col = {str(c): idx for idx, c in enumerate(clf.classes_)}
    out = np.zeros((raw_probs.shape[0], len(labels)), dtype=np.float64)
    for k, lbl in enumerate(labels):
        if lbl in cls_to_col:
            out[:, k] = raw_probs[:, cls_to_col[lbl]]
    row_sums = np.sum(out, axis=1, keepdims=True)
    return np.where(row_sums > 0, out / np.maximum(row_sums, 1e-12), 1.0 / len(labels))


def _fit_predict_block(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    *,
    family: str,
    seed: int,
) -> np.ndarray:
    """Fit StandardScaler + small regularized model strictly on X_train; predict X_val."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    clf = _build_estimator(family, seed)
    clf.fit(X_tr_s, y_train)
    return _align_probs(clf, clf.predict_proba(X_va_s))


def _mask_feature_matrix(
    df: pd.DataFrame,
    groups: dict[str, list[str]],
    power_linked_cols: list[str],
    masks: np.ndarray,
    feature_cols: list[str],
) -> np.ndarray:
    """Apply binary physical modality masks (N, 3) + append mask indicators cleanly."""
    work = df[feature_cols].copy()
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    mat = work.to_numpy(dtype=np.float64, copy=True)

    for m_idx, mod in enumerate(PHYSICAL_MODS):
        dropped = masks[:, m_idx] < 0.5
        if not np.any(dropped):
            continue
        mod_cols = [col_to_idx[c] for c in groups.get(mod, []) if c in col_to_idx]
        if mod_cols:
            mat[np.ix_(dropped, mod_cols)] = 0.0
        if mod == "power":
            linked_idx = [col_to_idx[c] for c in power_linked_cols if c in col_to_idx]
            if linked_idx:
                mat[np.ix_(dropped, linked_idx)] = 0.0
    return np.hstack([mat, masks.astype(np.float64)])


def _augment_b4_training(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups: dict[str, list[str]],
    power_linked_cols: list[str],
    feature_cols: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean + seeded random modality-dropout training copies for B4."""
    n = len(df_tr)
    rng = np.random.default_rng(seed)

    full_masks = np.ones((n, 3), dtype=np.float64)
    X_full = _mask_feature_matrix(df_tr, groups, power_linked_cols, full_masks, feature_cols)

    aug_Xs = [X_full]
    aug_ys = [y_tr]
    for _ in range(2):
        masks = (rng.random((n, 3)) >= 0.25).astype(np.float64)
        # Keep at least one physical modality observed per augmented training window.
        all_zero = np.sum(masks, axis=1) == 0
        if np.any(all_zero):
            keep_idx = rng.integers(0, 3, size=int(np.sum(all_zero)))
            masks[all_zero, keep_idx] = 1.0
        aug_Xs.append(
            _mask_feature_matrix(df_tr, groups, power_linked_cols, masks, feature_cols)
        )
        aug_ys.append(y_tr)

    return np.vstack(aug_Xs), np.concatenate(aug_ys)


def _predict_probs_for_fold(
    method: str,
    family: str,
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    groups: dict[str, list[str]],
    power_linked_cols: list[str],
    seed: int,
    *,
    forced_drop_modality: str | None = None,
) -> np.ndarray:
    """Train on df_tr and predict class probabilities on df_va for one fold and seed."""
    y_tr = df_tr["label"].to_numpy(dtype=object)

    if method.startswith("B1_"):
        mod = method.split("_", 1)[1]
        cols = groups[mod]
        return _fit_predict_block(
            df_tr[cols].to_numpy(dtype=np.float64),
            y_tr,
            df_va[cols].to_numpy(dtype=np.float64),
            family=family,
            seed=seed,
        )

    if method == "B2_early_fusion":
        cols = [
            *groups["vibration"],
            *groups["acoustic"],
            *groups["power"],
            *groups["context"],
        ]
        return _fit_predict_block(
            df_tr[cols].to_numpy(dtype=np.float64),
            y_tr,
            df_va[cols].to_numpy(dtype=np.float64),
            family=family,
            seed=seed,
        )

    if method == "B3_late_fusion":
        per_mod_probs: list[np.ndarray] = []
        for idx, mod in enumerate(PHYSICAL_MODS):
            cols = groups[mod]
            p_m = _fit_predict_block(
                df_tr[cols].to_numpy(dtype=np.float64),
                y_tr,
                df_va[cols].to_numpy(dtype=np.float64),
                family=family,
                seed=seed + idx * 101,
            )
            per_mod_probs.append(p_m)
        avg = np.mean(per_mod_probs, axis=0)
        return avg / np.maximum(np.sum(avg, axis=1, keepdims=True), 1e-12)

    if method == "B4_mask_aware":
        cols = [
            *groups["vibration"],
            *groups["acoustic"],
            *groups["power"],
            *groups["context"],
        ]
        X_aug, y_aug = _augment_b4_training(
            df_tr, y_tr, groups, power_linked_cols, cols, seed=seed
        )
        va_masks = np.ones((len(df_va), 3), dtype=np.float64)
        if forced_drop_modality is not None:
            drop_idx = PHYSICAL_MODS.index(forced_drop_modality)
            va_masks[:, drop_idx] = 0.0
        X_va_masked = _mask_feature_matrix(
            df_va, groups, power_linked_cols, va_masks, cols
        )
        return _fit_predict_block(X_aug, y_aug, X_va_masked, family=family, seed=seed)

    raise ValueError(f"Unknown baseline method: {method!r}")


def _metric_bundle(y_true: Sequence[str], probs: np.ndarray) -> dict[str, float]:
    pred_idx = np.argmax(probs, axis=1)
    y_pred = [DEFAULT_LABELS[i] for i in pred_idx]
    abstained = [False] * len(y_true)
    return {
        "macro_f1": round(macro_f1(y_true, y_pred), 6),
        "macro_f1_fixed_3class": round(macro_f1(y_true, y_pred, labels=DEFAULT_LABELS), 6),
        "pr_auc": round(pr_auc(y_true, probs), 6),
        "ece": round(float(ece(y_true, probs, n_bins=15)), 6),
        "brier": round(brier(y_true, probs), 6),
        "coverage": round(coverage(abstained), 6),
        "selective_risk": round(selective_risk(y_true, y_pred, abstained), 6),
    }


def _agg_mean_std(items: list[dict[str, float]], *, ddof: int = 0) -> dict[str, dict[str, float]]:
    keys = list(items[0].keys())
    out: dict[str, dict[str, float]] = {}
    eff_ddof = ddof if len(items) > 1 else 0
    for k in keys:
        vals = np.array([item[k] for item in items], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=eff_ddof)), 6),
        }
    return out


def _cluster_bootstrap_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    run_ids: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified-over-all-classes run-cluster bootstrap CI for pooled Macro-F1."""
    unique_runs = sorted(set(run_ids))
    if not unique_runs:
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "valid_replicates": 0,
            "n_bootstrap": n_bootstrap,
        }
    run_to_idx: dict[str, np.ndarray] = {}
    rid_arr = np.asarray(run_ids, dtype=object)
    for r in unique_runs:
        run_to_idx[r] = np.where(rid_arr == r)[0]

    y_t_arr = np.asarray(y_true, dtype=object)
    y_p_arr = np.asarray(y_pred, dtype=object)
    rng = np.random.default_rng(seed)
    n_runs = len(unique_runs)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        sampled_runs = [unique_runs[int(i)] for i in rng.integers(0, n_runs, size=n_runs)]
        idx = np.concatenate([run_to_idx[r] for r in sampled_runs])
        if len(set(y_t_arr[idx].tolist())) < len(DEFAULT_LABELS):
            continue
        scores.append(macro_f1(y_t_arr[idx].tolist(), y_p_arr[idx].tolist(), labels=DEFAULT_LABELS))

    if not scores:
        # Fallback if fixture has fewer than 3 classes across runs
        fallback = macro_f1(y_true, y_pred)
        return {
            "mean": round(fallback, 6),
            "std": 0.0,
            "median": round(fallback, 6),
            "ci95_low": round(fallback, 6),
            "ci95_high": round(fallback, 6),
            "valid_replicates": 0,
            "n_bootstrap": n_bootstrap,
        }
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        "valid_replicates": int(len(arr)),
        "n_bootstrap": int(n_bootstrap),
    }


def _perm_worker_baseline(task: tuple[Any, ...]) -> float:
    """Single within-training-fold label permutation worker for a baseline method+family."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    method, family, dev_df, folds, groups, power_linked, seed, perm_seed, forced_drop = task
    rng = np.random.default_rng(perm_seed)
    oof_y: list[str] = []
    oof_p: list[np.ndarray] = []
    for fold in folds:
        tr_runs = set(fold["train_runs"])
        va_runs = set(fold["val_runs"])
        df_tr = dev_df[dev_df["run_id"].isin(tr_runs)].reset_index(drop=True).copy()
        df_va = dev_df[dev_df["run_id"].isin(va_runs)].reset_index(drop=True)
        if df_va.empty:
            continue
        df_tr["label"] = rng.permutation(df_tr["label"].to_numpy(dtype=object))
        probs = _predict_probs_for_fold(
            method,
            family,
            df_tr,
            df_va,
            groups,
            power_linked,
            seed=int(seed),
            forced_drop_modality=forced_drop,
        )
        oof_y.extend(df_va["label"].tolist())
        oof_p.append(probs)
    oof_probs = np.vstack(oof_p)
    y_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(oof_probs, axis=1)]
    present_labels = sorted(set(oof_y))
    return macro_f1(oof_y, y_pred, labels=present_labels)


def _compute_permutation_null(
    *,
    observed_f1: float,
    method: str,
    family: str,
    dev_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    seed: int,
    n_permutations: int,
    max_workers: int = 4,
    forced_drop_modality: str | None = None,
) -> dict[str, Any]:
    if n_permutations <= 0:
        return {
            "n_permutations": 0,
            "null_mean": None,
            "null_std": None,
            "null_p95": None,
            "null_max": None,
            "exceed_count": None,
            "p_value": None,
            "beats_null_p05": None,
        }
    tasks = [
        (
            method,
            family,
            dev_df,
            folds,
            groups,
            power_linked,
            int(seed),
            10_000 + int(seed) * 1000 + p_idx,
            forced_drop_modality,
        )
        for p_idx in range(n_permutations)
    ]
    if max_workers > 1 and n_permutations >= 8:
        workers = min(4, int(max_workers), n_permutations)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            null_scores = list(ex.map(_perm_worker_baseline, tasks))
    else:
        null_scores = [_perm_worker_baseline(t) for t in tasks]

    arr = np.asarray(null_scores, dtype=np.float64)
    exceed = int(np.sum(arr >= observed_f1))
    p_val = float((1 + exceed) / (len(arr) + 1))
    return {
        "n_permutations": int(n_permutations),
        "null_mean": round(float(np.mean(arr)), 6),
        "null_std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
        "null_p95": round(float(np.percentile(arr, 95)), 6),
        "null_max": round(float(np.max(arr)), 6),
        "exceed_count": exceed,
        "p_value": round(p_val, 6),
        "beats_null_p05": bool(p_val < 0.05),
    }


def load_dev_inputs(data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load features, splits, and feature groups strictly filtered to DEV runs (train+val)."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    fg = json.loads((data_dir / "feature_groups.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(data_dir / "features_imi_vm20i.parquet")

    # Never inspect or include held-out outer test runs in baseline training/tuning.
    dev_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    dev_pool = set(splits["fold_population_run_ids"])
    observed_runs = {str(r) for r in dev_df["run_id"].unique()}
    if not observed_runs.issubset(dev_pool):
        raise ValueError(
            f"Unexpected non-DEV runs in baseline data: {sorted(observed_runs - dev_pool)}"
        )
    return dev_df, splits, fg


def evaluate_baseline(
    method: str,
    family: str,
    dev_df: pd.DataFrame,
    splits: dict[str, Any],
    fg: dict[str, Any],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_permutations: int = 200,
    n_bootstrap: int = 1000,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run one baseline method+family across DEV group folds with fold, bootstrap & null stats."""
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    folds = splits["group_k_folds"]

    fold_results: list[dict[str, Any]] = []
    seed_oof_metrics: list[dict[str, float]] = []
    oof_probs_by_seed: list[np.ndarray] = []
    oof_y_ref: list[str] = []
    oof_runs_ref: list[str] = []

    for seed in seeds:
        oof_y: list[str] = []
        oof_runs: list[str] = []
        oof_p: list[np.ndarray] = []
        for fold in folds:
            tr_runs = set(fold["train_runs"])
            va_runs = set(fold["val_runs"])
            df_tr = dev_df[dev_df["run_id"].isin(tr_runs)].reset_index(drop=True)
            df_va = dev_df[dev_df["run_id"].isin(va_runs)].reset_index(drop=True)
            if df_va.empty:
                continue
            probs = _predict_probs_for_fold(
                method, family, df_tr, df_va, groups, power_linked, seed=int(seed)
            )
            oof_y.extend(df_va["label"].tolist())
            oof_runs.extend(df_va["run_id"].tolist())
            oof_p.append(probs)

        oof_probs = np.vstack(oof_p)
        oof_probs_by_seed.append(oof_probs)
        if not oof_y_ref:
            oof_y_ref = list(oof_y)
            oof_runs_ref = list(oof_runs)
        seed_oof_metrics.append(_metric_bundle(oof_y, oof_probs))

    for fold in folds:
        tr_runs = set(fold["train_runs"])
        va_runs = set(fold["val_runs"])
        df_tr = dev_df[dev_df["run_id"].isin(tr_runs)].reset_index(drop=True)
        df_va = dev_df[dev_df["run_id"].isin(va_runs)].reset_index(drop=True)
        if df_va.empty:
            continue
        y_va = df_va["label"].tolist()
        per_seed = []
        for seed in seeds:
            probs = _predict_probs_for_fold(
                method, family, df_tr, df_va, groups, power_linked, seed=int(seed)
            )
            per_seed.append(_metric_bundle(y_va, probs))
        fold_results.append(
            {
                "fold": int(fold["fold"]),
                "val_runs": list(fold["val_runs"]),
                "n_val_windows": len(df_va),
                "metrics": _agg_mean_std(per_seed, ddof=0),
            }
        )

    fold_means_per_fold = [
        {k: v["mean"] for k, v in fr["metrics"].items()} for fr in fold_results
    ]
    across_folds = _agg_mean_std(fold_means_per_fold, ddof=1)

    mean_oof_probs = np.mean(oof_probs_by_seed, axis=0)
    mean_oof_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(mean_oof_probs, axis=1)]
    run_bootstrap = _cluster_bootstrap_f1(
        oof_y_ref,
        mean_oof_pred,
        oof_runs_ref,
        n_bootstrap=n_bootstrap,
        seed=int(seeds[0]),
    )
    overall_oof = _agg_mean_std(seed_oof_metrics, ddof=0)
    perm_null = _compute_permutation_null(
        observed_f1=overall_oof["macro_f1"]["mean"],
        method=method,
        family=family,
        dev_df=dev_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        seed=int(seeds[0]),
        n_permutations=n_permutations,
        max_workers=max_workers,
    )

    result: dict[str, Any] = {
        "method": method,
        "family": family,
        "seeds": list(seeds),
        "n_folds": len(fold_results),
        "overall_oof": overall_oof,
        "across_folds": across_folds,
        "run_cluster_bootstrap": run_bootstrap,
        "permutation_null": perm_null,
        "uncertainty_note": (
            "seed std is 0.0000 for deterministic HGB (n<10k); statistical uncertainty "
            "is given by across_folds (ddof=1), run_cluster_bootstrap, and permutation_null."
        ),
        "per_fold": fold_results,
    }

    if method == "B4_mask_aware":
        # Measure B4 retention under single-modality masking across DEV folds
        complete_f1 = result["overall_oof"]["macro_f1"]["mean"]
        drop_summary: dict[str, Any] = {}
        for drop_mod in PHYSICAL_MODS:
            drop_seed_metrics = []
            drop_fold_metrics_by_fold: dict[int, list[dict[str, float]]] = {}
            drop_probs_by_seed: list[np.ndarray] = []
            for seed in seeds:
                oof_y, oof_p = [], []
                for fold in folds:
                    tr_runs = set(fold["train_runs"])
                    va_runs = set(fold["val_runs"])
                    df_tr = dev_df[dev_df["run_id"].isin(tr_runs)].reset_index(drop=True)
                    df_va = dev_df[dev_df["run_id"].isin(va_runs)].reset_index(drop=True)
                    if df_va.empty:
                        continue
                    probs = _predict_probs_for_fold(
                        method,
                        family,
                        df_tr,
                        df_va,
                        groups,
                        power_linked,
                        seed=int(seed),
                        forced_drop_modality=drop_mod,
                    )
                    fid = int(fold["fold"])
                    drop_fold_metrics_by_fold.setdefault(fid, []).append(
                        _metric_bundle(df_va["label"].tolist(), probs)
                    )
                    oof_y.extend(df_va["label"].tolist())
                    oof_p.append(probs)
                stacked = np.vstack(oof_p)
                drop_probs_by_seed.append(stacked)
                m = _metric_bundle(oof_y, stacked)
                m["retention"] = round(retention(m["macro_f1"], complete_f1), 6)
                drop_seed_metrics.append(m)
            drop_agg = _agg_mean_std(drop_seed_metrics, ddof=0)
            drop_fold_means = [
                {k: v["mean"] for k, v in _agg_mean_std(items).items()}
                for items in drop_fold_metrics_by_fold.values()
            ]
            mean_drop_probs = np.mean(drop_probs_by_seed, axis=0)
            mean_drop_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(mean_drop_probs, axis=1)]
            drop_agg["across_folds"] = _agg_mean_std(drop_fold_means, ddof=1)
            drop_agg["run_cluster_bootstrap"] = _cluster_bootstrap_f1(
                oof_y_ref,
                mean_drop_pred,
                oof_runs_ref,
                n_bootstrap=n_bootstrap,
                seed=int(seeds[0]),
            )
            drop_agg["permutation_null"] = _compute_permutation_null(
                observed_f1=drop_agg["macro_f1"]["mean"],
                method=method,
                family=family,
                dev_df=dev_df,
                folds=folds,
                groups=groups,
                power_linked=power_linked,
                seed=int(seeds[0]),
                n_permutations=n_permutations,
                max_workers=max_workers,
                forced_drop_modality=drop_mod,
            )
            drop_summary[f"drop_{drop_mod}"] = drop_agg
        result["b4_mask_dropout_oof"] = drop_summary

    return result


def run_all_baselines(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    output_dir: Path = REPO_ROOT / "artifacts" / "baselines",
    methods: Sequence[str] = BASELINE_METHODS,
    families: Sequence[str] = MODEL_FAMILIES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_permutations: int = 200,
    n_bootstrap: int = 1000,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run all requested DEV baseline suites and persist summary + config hash."""
    dev_df, splits, fg = load_dev_inputs(data_dir)
    config = {
        "machine_config": "imi_vm20i",
        "evaluation_pool": "DEV_train_plus_val_5fold",
        "methods": list(methods),
        "families": list(families),
        "seeds": [int(s) for s in seeds],
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "feature_count": len(fg["model_feature_columns"]),
        "n_dev_windows": len(dev_df),
        "n_dev_runs": int(dev_df["run_id"].nunique()),
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    runs_list: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for method in methods:
        for family in families:
            method_cfg = {
                "machine_config": config["machine_config"],
                "evaluation_pool": config["evaluation_pool"],
                "method": method,
                "family": family,
                "seeds": config["seeds"],
                "n_permutations": config["n_permutations"],
                "n_bootstrap": config["n_bootstrap"],
                "feature_count": config["feature_count"],
                "n_dev_windows": config["n_dev_windows"],
                "n_dev_runs": config["n_dev_runs"],
            }
            method_config_hash = hashlib.sha256(
                json.dumps(method_cfg, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]

            print(
                f"[baselines] running {method} [{family}] (perms={n_permutations})...",
                flush=True,
            )
            res = evaluate_baseline(
                method,
                family,
                dev_df,
                splits,
                fg,
                seeds=seeds,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                max_workers=max_workers,
            )
            res["config_hash"] = config_hash
            res["method_config_hash"] = method_config_hash
            runs_list.append(res)

            oof = res["overall_oof"]
            af = res["across_folds"]
            rb = res["run_cluster_bootstrap"]
            pn = res["permutation_null"]
            table_rows.append(
                {
                    "method": method,
                    "family": family,
                    "macro_f1_mean": oof["macro_f1"]["mean"],
                    "macro_f1_std": oof["macro_f1"]["std"],
                    "fold_fixed_macro_f1_mean": af["macro_f1_fixed_3class"]["mean"],
                    "fold_fixed_macro_f1_std": af["macro_f1_fixed_3class"]["std"],
                    "fold_present_macro_f1_mean": af["macro_f1"]["mean"],
                    "fold_present_macro_f1_std": af["macro_f1"]["std"],
                    "bootstrap_f1_mean": rb["mean"],
                    "bootstrap_f1_ci95_low": rb["ci95_low"],
                    "bootstrap_f1_ci95_high": rb["ci95_high"],
                    "perm_null_mean": pn["null_mean"],
                    "perm_null_std": pn["null_std"],
                    "perm_p_value": pn["p_value"],
                    "pr_auc_mean": oof["pr_auc"]["mean"],
                    "pr_auc_std": oof["pr_auc"]["std"],
                    "ece_mean": oof["ece"]["mean"],
                    "ece_std": oof["ece"]["std"],
                    "brier_mean": oof["brier"]["mean"],
                    "brier_std": oof["brier"]["std"],
                    "config_hash": config_hash,
                    "method_config_hash": method_config_hash,
                }
            )

    summary_doc = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_hash": config_hash,
        "results": runs_list,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "dev_baselines_summary.json"
    table_path = output_dir / "dev_baselines_table.csv"
    summary_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    pd.DataFrame(table_rows).to_csv(table_path, index=False)
    return summary_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TARANG DEV-only 5-fold 5-seed baseline suite")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "baselines")
    parser.add_argument("--method", choices=[*BASELINE_METHODS, "all"], default="all")
    parser.add_argument("--family", choices=[*MODEL_FAMILIES, "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)

    methods = BASELINE_METHODS if args.method == "all" else (args.method,)
    families = MODEL_FAMILIES if args.family == "all" else (args.family,)
    doc = run_all_baselines(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        methods=methods,
        families=families,
        seeds=args.seeds,
        n_permutations=args.n_permutations,
        n_bootstrap=args.n_bootstrap,
        max_workers=args.max_workers,
    )
    for row in doc["results"]:
        oof = row["overall_oof"]
        af = row["across_folds"]
        rb = row["run_cluster_bootstrap"]
        pn = row["permutation_null"]
        print(
            f"{row['method']:16s} [{row['family']}] "
            f"OOF={oof['macro_f1']['mean']:.4f} (seed_std={oof['macro_f1']['std']:.4f}) "
            f"fold3={af['macro_f1_fixed_3class']['mean']:.4f}"
            f"+/-{af['macro_f1_fixed_3class']['std']:.4f} "
            f"boot=[{rb['ci95_low']:.4f},{rb['ci95_high']:.4f}] "
            f"p={pn['p_value']} mhash={row['method_config_hash']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
