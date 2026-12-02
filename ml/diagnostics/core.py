"""Statistical diagnostics, null models, domain-shift metrics, and candidate transforms."""

from __future__ import annotations

import os

# Must be set before importing numpy/sklearn to avoid OpenMP thread oversubscription in pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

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
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)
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


def _safe_balanced_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Compute balanced accuracy without warnings when predictions contain extra labels."""
    present = sorted(set(y_true))
    if not present:
        return 0.0
    recalls = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return float(np.mean(recalls))


def _compute_ovr_auroc(
    y_true: Sequence[str],
    prob_mat: np.ndarray,
    labels: Sequence[str],
) -> tuple[float | None, dict[str, float | None]]:
    """Compute macro OvR AUROC and per-class OvR AUROC (handles binary and multiclass)."""
    lbl_list = list(labels)
    y_arr = np.asarray(list(y_true), dtype=object)
    per_cls: dict[str, float | None] = {}
    valid_scores: list[float] = []
    for i, lbl in enumerate(lbl_list):
        y_bin = (y_arr == lbl).astype(np.int32)
        if len(set(y_bin.tolist())) < 2:
            per_cls[lbl] = None
            continue
        score = float(roc_auc_score(y_bin, prob_mat[:, i]))
        per_cls[lbl] = round(score, 6)
        valid_scores.append(score)
    if len(valid_scores) < len(lbl_list):
        return (round(float(np.mean(valid_scores)), 6) if valid_scores else None), per_cls
    return round(float(np.mean(valid_scores)), 6), per_cls


def _summarize_boot_array(values: Sequence[float]) -> dict[str, float]:
    """Summarize bootstrap replicates cleanly."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "median": round(float(np.median(arr)), 6),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
    }


def cluster_bootstrap_metrics(
    run_ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    prob_mat: np.ndarray | None = None,
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run-cluster bootstrap CIs for Macro-F1, BalAcc, per-class recall, and OvR AUROC."""
    lbl_list = list(labels)
    r_arr = np.asarray(list(run_ids), dtype=object)
    yt = np.asarray(list(y_true), dtype=object)
    yp = np.asarray(list(y_pred), dtype=object)
    unique_runs = sorted(set(r_arr.tolist()))
    run_indices = {r: np.where(r_arr == r)[0] for r in unique_runs}

    rng = np.random.default_rng(seed)
    n_runs = len(unique_runs)
    f1_scores: list[float] = []
    bal_acc_scores: list[float] = []
    auroc_scores: list[float] = []
    recall_scores: dict[str, list[float]] = {lbl: [] for lbl in lbl_list}
    class_auroc_scores: dict[str, list[float]] = {lbl: [] for lbl in lbl_list}

    for _ in range(n_boot):
        sampled_runs = rng.choice(unique_runs, size=n_runs, replace=True)
        idx = np.concatenate([run_indices[r] for r in sampled_runs])
        yt_b = yt[idx]
        yp_b = yp[idx]
        if len(set(yt_b.tolist())) < len(lbl_list):
            continue
        yt_list = yt_b.tolist()
        yp_list = yp_b.tolist()
        f1_scores.append(macro_f1(yt_list, yp_list, labels=lbl_list))
        bal_acc_scores.append(float(balanced_accuracy_score(yt_list, yp_list)))
        recs = recall_score(yt_list, yp_list, labels=lbl_list, average=None, zero_division=0)
        for i, lbl in enumerate(lbl_list):
            recall_scores[lbl].append(float(recs[i]))
        if prob_mat is not None:
            macro_auc, cls_aucs = _compute_ovr_auroc(yt_list, prob_mat[idx], lbl_list)
            if macro_auc is not None:
                auroc_scores.append(macro_auc)
            for lbl, val in cls_aucs.items():
                if val is not None:
                    class_auroc_scores[lbl].append(val)

    macro_f1_summary = _summarize_boot_array(f1_scores)
    macro_f1_summary["valid_replicates"] = len(f1_scores)
    out: dict[str, Any] = {
        **macro_f1_summary,
        "macro_f1": macro_f1_summary,
        "balanced_accuracy": {
            **_summarize_boot_array(bal_acc_scores),
            "valid_replicates": len(bal_acc_scores),
        },
        "per_class_recall": {
            lbl: {**_summarize_boot_array(vals), "valid_replicates": len(vals)}
            for lbl, vals in recall_scores.items()
        },
    }
    if prob_mat is not None:
        out["ovr_auroc"] = {
            **_summarize_boot_array(auroc_scores),
            "valid_replicates": len(auroc_scores),
        }
        out["per_class_ovr_auroc"] = {
            lbl: {**_summarize_boot_array(vals), "valid_replicates": len(vals)}
            for lbl, vals in class_auroc_scores.items()
        }
    return out


def cluster_bootstrap_macro_f1(
    run_ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Backward-compatible wrapper returning Macro-F1 run-cluster bootstrap summary."""
    full = cluster_bootstrap_metrics(
        run_ids, y_true, y_pred, None, labels=labels, n_boot=n_boot, seed=seed
    )
    return dict(full["macro_f1"])


def majority_baseline_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> dict[str, Any]:
    """Evaluate training-fold majority-class baseline under exact group folds."""
    lbl_list = list(labels)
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
    bal_acc = _safe_balanced_accuracy(oof_y, oof_p) if oof_y else 0.0
    return {
        "pooled_macro_f1": round(macro_f1(oof_y, oof_p, labels=lbl_list), 6),
        "pooled_balanced_accuracy": round(bal_acc, 6),
        "accuracy": round(acc, 6),
    }


def _random_null_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    mode: str,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 1,000-draw stratified or uniform random null across OOF, folds, and runs."""
    if mode not in {"stratified", "uniform"}:
        raise ValueError(f"Unsupported random null mode: {mode!r}")
    rng = np.random.default_rng(seed)
    lbl_list = list(labels)
    k = len(lbl_list)
    active_folds = [f for f in folds if not df[df["run_id"].isin(f["val_runs"])].empty]

    fold_probs: list[tuple[int, np.ndarray, list[str], list[str]]] = []
    for fold in active_folds:
        df_tr = df[df["run_id"].isin(fold["train_runs"])]
        df_va = df[df["run_id"].isin(fold["val_runs"])]
        if mode == "stratified":
            counts = Counter(df_tr["label"].tolist())
            tot = sum(counts.values())
            probs = np.array([counts.get(c, 0) / max(1, tot) for c in lbl_list], dtype=np.float64)
            probs = probs / np.sum(probs)
        else:
            probs = np.full(k, 1.0 / k, dtype=np.float64)
        fold_probs.append(
            (
                int(fold["fold"]),
                probs,
                df_va["label"].tolist(),
                df_va["run_id"].astype(str).tolist(),
            )
        )

    all_runs = sorted({rid for _fid, _pr, _yv, rids in fold_probs for rid in rids})
    oof_f1s: list[float] = []
    oof_bal_accs: list[float] = []
    oof_accs: list[float] = []
    fold_fixed_acc: dict[int, list[float]] = {fid: [] for fid, *_ in fold_probs}
    fold_present_acc: dict[int, list[float]] = {fid: [] for fid, *_ in fold_probs}
    fold_bal_acc: dict[int, list[float]] = {fid: [] for fid, *_ in fold_probs}
    run_fixed_acc: dict[str, list[float]] = {r: [] for r in all_runs}
    run_bal_acc: dict[str, list[float]] = {r: [] for r in all_runs}

    for _ in range(n_draws):
        oof_y: list[str] = []
        oof_p: list[str] = []
        oof_rids: list[str] = []
        for fid, probs, y_va, rids in fold_probs:
            preds = rng.choice(lbl_list, size=len(y_va), p=probs).tolist()
            oof_y.extend(y_va)
            oof_p.extend(preds)
            oof_rids.extend(rids)
            fold_fixed_acc[fid].append(macro_f1(y_va, preds, labels=lbl_list))
            fold_present_acc[fid].append(macro_f1(y_va, preds, labels=None))
            fold_bal_acc[fid].append(_safe_balanced_accuracy(y_va, preds))

        oof_f1s.append(macro_f1(oof_y, oof_p, labels=lbl_list))
        oof_bal_accs.append(_safe_balanced_accuracy(oof_y, oof_p))
        oof_accs.append(float(np.mean(np.asarray(oof_y) == np.asarray(oof_p))))

        r_arr = np.asarray(oof_rids, dtype=object)
        y_arr = np.asarray(oof_y, dtype=object)
        p_arr = np.asarray(oof_p, dtype=object)
        for rid in all_runs:
            mask = r_arr == rid
            yr = y_arr[mask].tolist()
            pr = p_arr[mask].tolist()
            run_fixed_acc[rid].append(macro_f1(yr, pr, labels=lbl_list))
            run_bal_acc[rid].append(_safe_balanced_accuracy(yr, pr))

    f1_arr = np.asarray(oof_f1s, dtype=np.float64)
    bal_arr = np.asarray(oof_bal_accs, dtype=np.float64)
    return {
        "mode": mode,
        "n_draws": n_draws,
        "pooled_macro_f1_mean": round(float(np.mean(f1_arr)), 6),
        "pooled_macro_f1_std": round(float(np.std(f1_arr, ddof=1)) if n_draws > 1 else 0.0, 6),
        "pooled_macro_f1_ci95_low": round(float(np.percentile(f1_arr, 2.5)), 6),
        "pooled_macro_f1_ci95_high": round(float(np.percentile(f1_arr, 97.5)), 6),
        "pooled_balanced_accuracy_mean": round(float(np.mean(bal_arr)), 6),
        "pooled_balanced_accuracy_std": round(
            float(np.std(bal_arr, ddof=1)) if n_draws > 1 else 0.0, 6
        ),
        "pooled_balanced_accuracy_ci95_low": round(float(np.percentile(bal_arr, 2.5)), 6),
        "pooled_balanced_accuracy_ci95_high": round(float(np.percentile(bal_arr, 97.5)), 6),
        "accuracy_mean": round(float(np.mean(oof_accs)), 6),
        "ovr_auroc_chance": 0.5,
        "per_fold_expected": {
            str(fid): {
                "fixed_classes_macro_f1": round(float(np.mean(fold_fixed_acc[fid])), 6),
                "present_classes_macro_f1": round(float(np.mean(fold_present_acc[fid])), 6),
                "balanced_accuracy": round(float(np.mean(fold_bal_acc[fid])), 6),
            }
            for fid, *_ in fold_probs
        },
        "per_run_expected": {
            rid: {
                "fixed_classes_macro_f1": round(float(np.mean(run_fixed_acc[rid])), 6),
                "balanced_accuracy": round(float(np.mean(run_bal_acc[rid])), 6),
            }
            for rid in all_runs
        },
    }


def stratified_random_baseline_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate empirical class-prior stratified random predictor under exact group folds."""
    return _random_null_oof(
        df, folds, mode="stratified", labels=labels, n_draws=n_draws, seed=seed
    )


def uniform_random_baseline_oof(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_draws: int = 1000,
    seed: int = 43,
) -> dict[str, Any]:
    """Evaluate uniform 1/K random predictor under exact group folds."""
    return _random_null_oof(
        df, folds, mode="uniform", labels=labels, n_draws=n_draws, seed=seed
    )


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
                    X_tr_raw = Y_tr_phys - np.asarray(ridge.predict(C_tr)).reshape(Y_tr_phys.shape)
                    X_va_raw = Y_va_phys - np.asarray(ridge.predict(C_va)).reshape(Y_va_phys.shape)

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_raw)
        X_va_s = sc.transform(X_va_raw)
        fold_arrays.append((X_tr_s, y_tr, X_va_s, y_va))

    return fold_arrays, y_repeats, val_run_ids


def summarize_predictions(
    method: str,
    oof_y: Sequence[str],
    oof_pred: Sequence[str],
    oof_prob_mat: np.ndarray,
    per_fold_rows: Sequence[dict[str, Any]],
    val_run_ids: Sequence[str],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Summarize pooled OOF, per-fold, per-run, and run-cluster bootstrap metrics uniformly."""
    lbl_list = list(labels)
    y_list = list(oof_y)
    p_list = list(oof_pred)
    n_total = len(y_list)

    obs_pooled_f1 = macro_f1(y_list, p_list, labels=lbl_list)
    obs_bal_acc = float(balanced_accuracy_score(y_list, p_list)) if n_total else 0.0
    obs_macro_auc, per_cls_auc = _compute_ovr_auroc(y_list, oof_prob_mat, lbl_list)
    obs_pr_auc = pr_auc(y_list, oof_prob_mat, labels=lbl_list)
    cm = confusion_matrix(y_list, p_list, labels=lbl_list)
    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_list, p_list, labels=lbl_list, zero_division=0
    )

    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "ovr_auroc": round(float(per_cls_auc[lbl]), 4)
            if per_cls_auc.get(lbl) is not None
            else None,
            "support": int(sup[i]),
            "prevalence": round(float(sup[i] / max(1, n_total)), 6),
        }
        for i, lbl in enumerate(lbl_list)
    }
    prevalence = {
        lbl: {
            "count": int(sup[i]),
            "fraction": round(float(sup[i] / max(1, n_total)), 6),
        }
        for i, lbl in enumerate(lbl_list)
    }

    r_arr = np.asarray(list(val_run_ids), dtype=object)
    y_arr = np.asarray(y_list, dtype=object)
    p_arr = np.asarray(p_list, dtype=object)
    per_run_rows: list[dict[str, Any]] = []
    for rid in sorted(set(r_arr.tolist())):
        mask = r_arr == rid
        yr = y_arr[mask].tolist()
        pr = p_arr[mask].tolist()
        per_run_rows.append(
            {
                "run_id": str(rid),
                "n_windows": len(yr),
                "classes_present": sorted(set(yr)),
                "fixed_classes_macro_f1": round(macro_f1(yr, pr, labels=lbl_list), 6),
                "balanced_accuracy": round(_safe_balanced_accuracy(yr, pr), 6),
                "accuracy": round(float(np.mean(np.asarray(yr) == np.asarray(pr))), 6),
            }
        )

    fold_present_f1s = [float(r["present_classes_macro_f1"]) for r in per_fold_rows]
    fold_fixed_f1s = [float(r["fixed_classes_macro_f1"]) for r in per_fold_rows]
    fold_bal_accs = [float(r["balanced_accuracy"]) for r in per_fold_rows]
    boot = cluster_bootstrap_metrics(
        val_run_ids, y_list, p_list, oof_prob_mat, labels=lbl_list, n_boot=n_boot, seed=seed
    )

    out: dict[str, Any] = {
        "method": method,
        "pooled_oof_macro_f1": round(obs_pooled_f1, 6),
        "pooled_oof_balanced_accuracy": round(obs_bal_acc, 6),
        "pooled_oof_ovr_auroc": obs_macro_auc,
        "pooled_oof_pr_auc": round(obs_pr_auc, 6),
        "accuracy": round(float(np.mean(y_arr == p_arr)), 6),
        "prevalence": prevalence,
        "per_class": per_class,
        "confusion_matrix": {"labels": lbl_list, "matrix": cm.tolist()},
        "per_fold": list(per_fold_rows),
        "per_run": per_run_rows,
        "fold_present_macro_f1_mean": round(float(np.mean(fold_present_f1s)), 6),
        "fold_present_macro_f1_std": round(
            float(np.std(fold_present_f1s, ddof=1)) if len(fold_present_f1s) > 1 else 0.0, 6
        ),
        "fold_fixed_macro_f1_mean": round(float(np.mean(fold_fixed_f1s)), 6),
        "fold_fixed_macro_f1_std": round(
            float(np.std(fold_fixed_f1s, ddof=1)) if len(fold_fixed_f1s) > 1 else 0.0, 6
        ),
        "fold_balanced_accuracy_mean": round(float(np.mean(fold_bal_accs)), 6),
        "fold_balanced_accuracy_std": round(
            float(np.std(fold_bal_accs, ddof=1)) if len(fold_bal_accs) > 1 else 0.0, 6
        ),
        "run_cluster_bootstrap": boot,
    }
    if len(lbl_list) == 2:
        out["binary_chance"] = {
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "positive_class": lbl_list[1],
            "positive_prevalence": prevalence[lbl_list[1]]["fraction"],
        }
    return out


def paired_comparison_against_ref(
    method_diag: dict[str, Any],
    ref_fold_scores: dict[str, dict[str, float]],
    ref_run_scores: dict[str, dict[str, float]],
    *,
    ref_name: str,
) -> dict[str, Any]:
    """Compute paired fold-level and run-level differences (method - ref)."""

    def _agg_deltas(
        items: Sequence[dict[str, Any]],
        id_key: str,
        ref_map: dict[str, dict[str, float]],
        metric_key: str,
    ) -> dict[str, Any]:
        deltas: list[float] = []
        per_item: dict[str, float] = {}
        wins = ties = losses = 0
        for row in items:
            item_id = str(row[id_key])
            if item_id not in ref_map:
                continue
            d = float(row[metric_key]) - float(ref_map[item_id][metric_key])
            deltas.append(d)
            per_item[item_id] = round(d, 6)
            if d > 1e-12:
                wins += 1
            elif d < -1e-12:
                losses += 1
            else:
                ties += 1
        arr = np.asarray(deltas, dtype=np.float64) if deltas else np.array([0.0])
        return {
            "n": len(deltas),
            "mean_delta": round(float(np.mean(arr)), 6),
            "std_delta": round(float(np.std(arr, ddof=1)) if len(deltas) > 1 else 0.0, 6),
            "median_delta": round(float(np.median(arr)), 6),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "per_unit_delta": per_item,
        }

    return {
        "reference": ref_name,
        "by_fold": {
            "balanced_accuracy": _agg_deltas(
                method_diag["per_fold"], "fold", ref_fold_scores, "balanced_accuracy"
            ),
            "fixed_classes_macro_f1": _agg_deltas(
                method_diag["per_fold"], "fold", ref_fold_scores, "fixed_classes_macro_f1"
            ),
        },
        "by_run": {
            "balanced_accuracy": _agg_deltas(
                method_diag["per_run"], "run_id", ref_run_scores, "balanced_accuracy"
            ),
            "fixed_classes_macro_f1": _agg_deltas(
                method_diag["per_run"], "run_id", ref_run_scores, "fixed_classes_macro_f1"
            ),
        },
    }


def classify_evidence_tier(
    diag_entry: dict[str, Any],
    stratified_null: dict[str, Any],
    uniform_null: dict[str, Any],
) -> dict[str, Any]:
    """Classify method into Tier (i)/(ii)/(iii) against stratified & uniform random nulls."""
    boot = diag_entry["run_cluster_bootstrap"]
    strat_f1 = float(stratified_null["pooled_macro_f1_mean"])
    unif_f1 = float(uniform_null["pooled_macro_f1_mean"])
    null_f1_ceiling = max(strat_f1, unif_f1)
    obs_f1 = float(diag_entry["pooled_oof_macro_f1"])
    f1_ci_low = float(boot["macro_f1"]["ci95_low"])
    f1_ci_high = float(boot["macro_f1"]["ci95_high"])

    strat_ba = float(stratified_null["pooled_balanced_accuracy_mean"])
    unif_ba = float(uniform_null["pooled_balanced_accuracy_mean"])
    null_ba_ceiling = max(strat_ba, unif_ba)
    obs_ba = float(diag_entry["pooled_oof_balanced_accuracy"])
    ba_ci_low = float(boot["balanced_accuracy"]["ci95_low"])
    ba_ci_high = float(boot["balanced_accuracy"]["ci95_high"])

    def _tier(obs: float, ci_low: float, threshold: float) -> str:
        if obs > threshold and ci_low > threshold:
            return "tier_1_ci_excludes_nulls"
        if obs > threshold:
            return "tier_2_point_only"
        return "tier_3_does_not_beat_nulls"

    return {
        "macro_f1_tier": _tier(obs_f1, f1_ci_low, null_f1_ceiling),
        "balanced_accuracy_tier": _tier(obs_ba, ba_ci_low, null_ba_ceiling),
        "observed_macro_f1": round(obs_f1, 6),
        "macro_f1_ci95": [round(f1_ci_low, 6), round(f1_ci_high, 6)],
        "random_null_macro_f1_ceiling": round(null_f1_ceiling, 6),
        "observed_balanced_accuracy": round(obs_ba, 6),
        "balanced_accuracy_ci95": [round(ba_ci_low, 6), round(ba_ci_high, 6)],
        "random_null_balanced_accuracy_ceiling": round(null_ba_ceiling, 6),
    }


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
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute observed OOF + per-fold + per-run + run-bootstrap metrics and permutation null."""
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
                "balanced_accuracy": round(_safe_balanced_accuracy(y_va_list, preds), 6),
            }
        )

    oof_prob_mat = np.vstack(oof_probs)
    summary = summarize_predictions(
        method,
        oof_y,
        oof_pred,
        oof_prob_mat,
        per_fold_rows,
        val_run_ids,
        labels=labels,
        seed=seed,
        n_boot=n_boot,
    )
    obs_pooled_f1 = float(summary["pooled_oof_macro_f1"])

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

    summary["permutation_null"] = {
        "n_permutations": len(null_scores),
        "null_mean": round(float(np.mean(null_arr)), 6),
        "null_std": round(float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0, 6),
        "null_p95": round(float(np.percentile(null_arr, 95)), 6),
        "null_max": round(float(np.max(null_arr)), 6),
        "exceed_count": exceed_count,
        "p_value": round(float(p_value), 6),
        "beats_null_p05": bool(p_value < 0.05),
    }
    return summary


def evaluate_b3_late_fusion(
    df: pd.DataFrame,
    folds: Sequence[dict[str, Any]],
    groups: dict[str, list[str]],
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate equal-weight B3 late fusion with full bootstrap, AUROC, and fold/run details."""
    lbl_list = list(labels)
    oof_y: list[str] = []
    oof_p: list[str] = []
    oof_probs: list[np.ndarray] = []
    val_run_ids: list[str] = []
    per_fold_rows: list[dict[str, Any]] = []

    for fold in folds:
        df_tr = df[df["run_id"].isin(fold["train_runs"])]
        df_va = df[df["run_id"].isin(fold["val_runs"])]
        if df_va.empty:
            continue
        per_mod = []
        for idx, mod in enumerate(("vibration", "acoustic", "power")):
            cols = groups[mod]
            sc = StandardScaler()
            clf = _build_estimator("hgb", seed=seed + idx * 101)
            clf.fit(sc.fit_transform(df_tr[cols].to_numpy(dtype=np.float64)), df_tr["label"])
            probs = _align_probs(
                clf, clf.predict_proba(sc.transform(df_va[cols].to_numpy(dtype=np.float64))),
                labels=lbl_list,
            )
            per_mod.append(probs)
        avg = np.mean(per_mod, axis=0)
        preds = [lbl_list[i] for i in np.argmax(avg, axis=1)]
        y_va = df_va["label"].tolist()
        oof_y.extend(y_va)
        oof_p.extend(preds)
        oof_probs.append(avg)
        val_run_ids.extend(df_va["run_id"].astype(str).tolist())
        per_fold_rows.append(
            {
                "fold": int(fold["fold"]),
                "val_runs": list(fold["val_runs"]),
                "n_val": len(y_va),
                "classes_present": sorted(set(y_va)),
                "present_classes_macro_f1": round(macro_f1(y_va, preds, labels=None), 6),
                "fixed_classes_macro_f1": round(macro_f1(y_va, preds, labels=lbl_list), 6),
                "balanced_accuracy": round(_safe_balanced_accuracy(y_va, preds), 6),
            }
        )

    return summarize_predictions(
        "B3_late_fusion",
        oof_y,
        oof_p,
        np.vstack(oof_probs),
        per_fold_rows,
        val_run_ids,
        labels=lbl_list,
        seed=seed,
        n_boot=n_boot,
    )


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
