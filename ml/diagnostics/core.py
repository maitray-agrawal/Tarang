"""Statistical diagnostics, null models, domain-shift metrics, and candidate transforms."""

from __future__ import annotations

import os
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.baselines import _align_probs, _build_estimator, _mask_feature_matrix  # noqa: E402
from ml.metrics import DEFAULT_LABELS, macro_f1, pr_auc  # noqa: E402

BINARY_LABELS: tuple[str, str] = ("normal", "not_normal")


def compute_eta_squared(values: np.ndarray, groups: Sequence[Any]) -> float:
    """Compute one-way ANOVA eta-squared (SS_between / SS_total) for a 1D feature."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    valid = np.isfinite(arr)
    arr = arr[valid]
    if arr.size < 2:
        return 0.0
    grp = np.asarray(list(groups), dtype=object)[valid]
    grand_mean = float(np.mean(arr))
    ss_total = float(np.sum(np.square(arr - grand_mean)))
    if ss_total <= 1e-18:
        return 0.0

    ss_between = 0.0
    for g in set(grp.tolist()):
        mask = grp == g
        n_g = int(np.sum(mask))
        if n_g > 0:
            diff = float(np.mean(arr[mask])) - grand_mean
            ss_between += n_g * (diff * diff)
    return float(np.clip(ss_between / ss_total, 0.0, 1.0))


def cramers_v(x: Sequence[Any], y: Sequence[Any]) -> float:
    """Compute bias-uncorrected Cramer's V association statistic in [0, 1]."""
    tab = pd.crosstab(pd.Series(list(x)), pd.Series(list(y))).to_numpy(dtype=np.float64)
    n = float(np.sum(tab))
    if n <= 0.0 or min(tab.shape) <= 1:
        return 0.0
    row_sums = np.sum(tab, axis=1, keepdims=True)
    col_sums = np.sum(tab, axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n
    mask = expected > 0
    chi2 = float(np.sum(np.square(tab[mask] - expected[mask]) / expected[mask]))
    denom = n * float(min(tab.shape[0] - 1, tab.shape[1] - 1))
    return float(np.sqrt(max(0.0, chi2 / denom))) if denom > 0 else 0.0


def cluster_bootstrap_macro_f1(
    run_ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap pooled Macro-F1 by resampling entire `run_id` clusters with replacement."""
    r_arr = np.asarray(list(run_ids), dtype=object)
    yt = np.asarray(list(y_true), dtype=object)
    yp = np.asarray(list(y_pred), dtype=object)
    unique_runs = sorted(set(r_arr.tolist()))
    run_indices = {r: np.where(r_arr == r)[0] for r in unique_runs}

    rng = np.random.default_rng(seed)
    scores: list[float] = []
    n_runs = len(unique_runs)
    for _ in range(n_boot):
        sampled_runs = rng.choice(unique_runs, size=n_runs, replace=True)
        idx = np.concatenate([run_indices[r] for r in sampled_runs])
        yt_b = yt[idx]
        yp_b = yp[idx]
        # Skip degenerate bootstrap samples lacking any class only if < len(labels)
        if len(set(yt_b.tolist())) < len(labels):
            continue
        scores.append(macro_f1(yt_b.tolist(), yp_b.tolist(), labels=labels))

    if not scores:
        val = macro_f1(list(y_true), list(y_pred), labels=labels)
        return {"mean": val, "std": 0.0, "median": val, "ci95_low": val, "ci95_high": val}
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        "valid_replicates": len(scores),
    }


def majority_baseline_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> dict[str, Any]:
    """Evaluate training-fold majority-class baseline under exact group folds."""
    oof_y: list[str] = []
    oof_p: list[str] = []
    for fold in folds:
        df_tr = df[df["run_id"].isin(fold["train_runs"])]
        df_va = df[df["run_id"].isin(fold["val_runs"])]
        if df_va.empty:
            continue
        maj = Counter(df_tr["label"].tolist()).most_common(1)[0][0]
        oof_y.extend(df_va["label"].tolist())
        oof_p.extend([maj] * len(df_va))
    acc = float(np.mean(np.asarray(oof_y) == np.asarray(oof_p))) if oof_y else 0.0
    return {
        "pooled_macro_f1": round(macro_f1(oof_y, oof_p, labels=labels), 6),
        "accuracy": round(acc, 6),
    }


def stratified_random_baseline_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_draws: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate empirical class-prior random sampling under exact group folds."""
    rng = np.random.default_rng(seed)
    f1s: list[float] = []
    accs: list[float] = []
    lbl_list = list(labels)
    for _ in range(n_draws):
        oof_y: list[str] = []
        oof_p: list[str] = []
        for fold in folds:
            df_tr = df[df["run_id"].isin(fold["train_runs"])]
            df_va = df[df["run_id"].isin(fold["val_runs"])]
            if df_va.empty:
                continue
            counts = Counter(df_tr["label"].tolist())
            tot = sum(counts.values())
            probs = np.array([counts.get(k, 0) / max(1, tot) for k in lbl_list], dtype=np.float64)
            probs = probs / np.sum(probs)
            preds = rng.choice(lbl_list, size=len(df_va), p=probs).tolist()
            oof_y.extend(df_va["label"].tolist())
            oof_p.extend(preds)
        f1s.append(macro_f1(oof_y, oof_p, labels=lbl_list))
        accs.append(float(np.mean(np.asarray(oof_y) == np.asarray(oof_p))))
    return {
        "pooled_macro_f1_mean": round(float(np.mean(f1s)), 6),
        "pooled_macro_f1_std": round(float(np.std(f1s, ddof=1)), 6),
        "accuracy_mean": round(float(np.mean(accs)), 6),
    }


def _perm_worker(args: tuple[Any, ...]) -> float:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    fold_arrays, labels, perm_seed, y_repeats = args
    rng = np.random.default_rng(perm_seed)
    oof_y: list[str] = []
    oof_pred: list[str] = []
    for X_tr_s, y_tr_raw, X_va_s, y_va_raw in fold_arrays:
        perm_y = rng.permutation(y_tr_raw)
        y_fit = np.tile(perm_y, y_repeats) if y_repeats > 1 else perm_y
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=80,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=12,
            random_state=42,
        )
        clf.fit(X_tr_s, y_fit)
        preds = [str(p) for p in clf.predict(X_va_s)]
        oof_y.extend(y_va_raw.tolist())
        oof_pred.extend(preds)
    return macro_f1(oof_y, oof_pred, labels=labels)


def prepare_fold_arrays_for_method(
    method: str,
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked_cols: Sequence[str],
    *,
    residualize_ctx: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int, list[str]]:
    """Build scaled (X_tr, y_tr, X_va, y_va) arrays once per fold for exact obs + perm null."""
    all_cols = [
        *groups["vibration"],
        *groups["acoustic"],
        *groups["power"],
        *groups["context"],
    ]
    phys_cols = [*groups["vibration"], *groups["acoustic"], *groups["power"]]
    ctx_cond_cols = [
        c
        for c in (
            "ctx_spindle_rpm_mean",
            "ctx_spindle_rpm_std",
            "ctx_feed_mm_s_mean",
            "ctx_feed_mm_s_std",
        )
        if c in df.columns
    ]

    fold_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    val_run_ids: list[str] = []
    y_repeats = 1

    for fold in folds:
        df_tr = df[df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_va = df[df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
        if df_va.empty:
            continue
        val_run_ids.extend(df_va["run_id"].astype(str).tolist())
        y_tr = df_tr["label"].to_numpy(dtype=object)
        y_va = df_va["label"].to_numpy(dtype=object)

        if method == "B4_mask_aware":
            y_repeats = 3
            n_tr = len(df_tr)
            rng_aug = np.random.default_rng(42)
            m_full = np.ones((n_tr, 3), dtype=np.float64)
            aug_blocks = [
                _mask_feature_matrix(df_tr, groups, list(power_linked_cols), m_full, all_cols)
            ]
            for _ in range(2):
                m = (rng_aug.random((n_tr, 3)) >= 0.25).astype(np.float64)
                zero_rows = np.sum(m, axis=1) == 0
                if np.any(zero_rows):
                    m[zero_rows, rng_aug.integers(0, 3, size=int(np.sum(zero_rows)))] = 1.0
                aug_blocks.append(
                    _mask_feature_matrix(df_tr, groups, list(power_linked_cols), m, all_cols)
                )
            X_tr_raw = np.vstack(aug_blocks)
            X_va_raw = _mask_feature_matrix(
                df_va,
                groups,
                list(power_linked_cols),
                np.ones((len(df_va), 3), dtype=np.float64),
                all_cols,
            )
        else:
            if method.startswith("B1_"):
                mod = method.split("_", 1)[1]
                cols = groups[mod]
            elif method == "B2_early_fusion":
                cols = all_cols
            else:
                raise ValueError(f"Unsupported method for direct array prep: {method!r}")

            X_tr_raw = df_tr[cols].to_numpy(dtype=np.float64)
            X_va_raw = df_va[cols].to_numpy(dtype=np.float64)

            if residualize_ctx and ctx_cond_cols:
                # Causal fold-fit Ridge residualization: predict features from TRAIN cutting context
                target_cols = [c for c in cols if c in phys_cols]
                if target_cols:
                    ctx_sc = StandardScaler()
                    C_tr = ctx_sc.fit_transform(df_tr[ctx_cond_cols].to_numpy(dtype=np.float64))
                    C_va = ctx_sc.transform(df_va[ctx_cond_cols].to_numpy(dtype=np.float64))
                    ridge = Ridge(alpha=10.0)
                    Y_tr_phys = df_tr[target_cols].to_numpy(dtype=np.float64)
                    Y_va_phys = df_va[target_cols].to_numpy(dtype=np.float64)
                    ridge.fit(C_tr, Y_tr_phys)
                    X_tr_raw = Y_tr_phys - ridge.predict(C_tr)
                    X_va_raw = Y_va_phys - ridge.predict(C_va)

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_raw)
        X_va_s = sc.transform(X_va_raw)
        fold_arrays.append((X_tr_s, y_tr, X_va_s, y_va))

    return fold_arrays, y_repeats, val_run_ids


def evaluate_observed_and_permutation_null(
    method: str,
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked_cols: Sequence[str],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_permutations: int = 200,
    seed: int = 42,
    residualize_ctx: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Compute observed OOF + per-fold + run-bootstrap metrics and permutation p-value."""
    active_folds = [
        f for f in folds if not df[df["run_id"].isin(f["val_runs"])].empty
    ]
    fold_arrays, y_repeats, val_run_ids = prepare_fold_arrays_for_method(
        method,
        df,
        active_folds,
        groups,
        power_linked_cols,
        residualize_ctx=residualize_ctx,
    )

    oof_y: list[str] = []
    oof_pred: list[str] = []
    oof_probs: list[np.ndarray] = []
    per_fold_rows: list[dict[str, Any]] = []

    for f_idx, (X_tr_s, y_tr_raw, X_va_s, y_va_raw) in enumerate(fold_arrays):
        y_fit = np.tile(y_tr_raw, y_repeats) if y_repeats > 1 else y_tr_raw
        clf = _build_estimator("hgb", seed=seed)
        clf.fit(X_tr_s, y_fit)
        probs = _align_probs(clf, clf.predict_proba(X_va_s), labels=labels)
        pred_idx = np.argmax(probs, axis=1)
        preds = [labels[i] for i in pred_idx]
        y_va_list = y_va_raw.tolist()

        oof_y.extend(y_va_list)
        oof_pred.extend(preds)
        oof_probs.append(probs)
        per_fold_rows.append(
            {
                "fold": int(active_folds[f_idx]["fold"]),
                "val_runs": list(active_folds[f_idx]["val_runs"]),
                "n_val": len(y_va_list),
                "classes_present": sorted(set(y_va_list)),
                "present_classes_macro_f1": round(macro_f1(y_va_list, preds, labels=None), 6),
                "fixed_classes_macro_f1": round(macro_f1(y_va_list, preds, labels=labels), 6),
            }
        )

    obs_pooled_f1 = macro_f1(oof_y, oof_pred, labels=labels)
    oof_prob_mat = np.vstack(oof_probs)
    obs_pr_auc = pr_auc(oof_y, oof_prob_mat, labels=labels)
    cm = confusion_matrix(oof_y, oof_pred, labels=list(labels))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        oof_y, oof_pred, labels=list(labels), zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }

    fold_present_f1s = [r["present_classes_macro_f1"] for r in per_fold_rows]
    fold_fixed_f1s = [r["fixed_classes_macro_f1"] for r in per_fold_rows]
    boot = cluster_bootstrap_macro_f1(
        val_run_ids, oof_y, oof_pred, labels=labels, n_boot=1000, seed=seed
    )

    # 200 within-training-fold label permutations
    perm_tasks = [
        (fold_arrays, list(labels), seed + 1000 + p_idx, y_repeats)
        for p_idx in range(n_permutations)
    ]
    workers = max(1, min(int(max_workers), os.cpu_count() or 1))
    if n_permutations > 0:
        if workers > 1 and n_permutations >= 16:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                null_scores = list(pool.map(_perm_worker, perm_tasks, chunksize=8))
        else:
            null_scores = [_perm_worker(t) for t in perm_tasks]
    else:
        null_scores = []

    null_arr = np.asarray(null_scores, dtype=np.float64) if null_scores else np.array([0.0])
    exceed_count = int(np.sum(null_arr >= obs_pooled_f1))
    p_value = (1.0 + exceed_count) / (1.0 + len(null_scores)) if null_scores else 1.0

    return {
        "method": method,
        "pooled_oof_macro_f1": round(obs_pooled_f1, 6),
        "pooled_oof_pr_auc": round(obs_pr_auc, 6),
        "accuracy": round(float(np.mean(np.asarray(oof_y) == np.asarray(oof_pred))), 6),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(labels), "matrix": cm.tolist()},
        "per_fold": per_fold_rows,
        "fold_present_macro_f1_mean": round(float(np.mean(fold_present_f1s)), 6),
        "fold_present_macro_f1_std": round(float(np.std(fold_present_f1s, ddof=1)), 6),
        "fold_fixed_macro_f1_mean": round(float(np.mean(fold_fixed_f1s)), 6),
        "fold_fixed_macro_f1_std": round(float(np.std(fold_fixed_f1s, ddof=1)), 6),
        "run_cluster_bootstrap": boot,
        "permutation_null": {
            "n_permutations": len(null_scores),
            "null_mean": round(float(np.mean(null_arr)), 6),
            "null_std": round(float(np.std(null_arr, ddof=1)), 6) if len(null_arr) > 1 else 0.0,
            "null_p95": round(float(np.percentile(null_arr, 95)), 6),
            "null_max": round(float(np.max(null_arr)), 6),
            "exceed_count": exceed_count,
            "p_value": round(float(p_value), 6),
            "beats_null_p05": bool(p_value < 0.05),
        },
    }


def robust_scale_by_run(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """Transductive per-run robust normalization: (x - median_run) / max(iqr_run, 1e-6)."""
    out = df.copy()
    cols = list(feature_cols)
    for _rid, idx in out.groupby("run_id").groups.items():
        block = out.loc[idx, cols].to_numpy(dtype=np.float64)
        med = np.median(block, axis=0)
        q75 = np.percentile(block, 75, axis=0)
        q25 = np.percentile(block, 25, axis=0)
        iqr = np.where((q75 - q25) < 1e-6, 1.0, q75 - q25)
        out.loc[idx, cols] = (block - med) / iqr
    return out


def binarize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse `abnormal` and `defective_tool` into `not_normal` vs `normal`."""
    out = df.copy()
    out["label"] = out["label"].apply(
        lambda v: "normal" if str(v) == "normal" else "not_normal"
    )
    return out
