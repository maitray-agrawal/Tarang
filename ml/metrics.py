"""Calibration, selective-prediction, and classification evaluation metrics for TARANG.

All functions handle edge cases (empty inputs, missing classes, zero coverage, exact bin
boundaries) deterministically without touching held-out data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_LABELS: tuple[str, ...] = ("normal", "abnormal", "defective_tool")


def _encode_labels(
    y_true: Sequence[Any],
    y_pred: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[Any]]:
    if labels is not None:
        ordered_labels = list(labels)
    else:
        seen = sorted({*y_true, *(y_pred if y_pred is not None else ())}, key=str)
        ordered_labels = seen
    idx_map = {lbl: i for i, lbl in enumerate(ordered_labels)}
    yt = np.array([idx_map[v] for v in y_true], dtype=np.int64)
    yp = np.array([idx_map[v] for v in y_pred], dtype=np.int64) if y_pred is not None else None
    return yt, yp, ordered_labels


def macro_f1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Sequence[Any] | None = None,
) -> float:
    """Compute unweighted Macro-F1 across classes present in `labels` (or union of y_true/y_pred).

    If `labels` is None, averages over unique classes present in `y_true` (matching standard
    multi-class evaluation when folds lack a rare class).
    """
    if len(y_true) == 0:
        return 0.0
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")

    eval_labels = list(labels) if labels is not None else sorted(set(y_true), key=str)
    yt = np.asarray(list(y_true), dtype=object)
    yp = np.asarray(list(y_pred), dtype=object)

    f1s: list[float] = []
    for cls in eval_labels:
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _binary_average_precision(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute step-function Average Precision: sum_k (R_k - R_{k-1}) * P_k."""
    pos_total = int(np.sum(y_bin == 1))
    if pos_total == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]
    tp_cum = np.cumsum(y_sorted == 1, dtype=np.float64)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precisions = tp_cum / ranks
    return float(np.sum(precisions[y_sorted == 1]) / pos_total)


def pr_auc(
    y_true: Sequence[Any],
    probs: np.ndarray | Sequence[Sequence[float]],
    *,
    labels: Sequence[Any] = DEFAULT_LABELS,
) -> float:
    """Compute macro one-vs-rest PR-AUC (Average Precision) across classes present in `y_true`."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] != n:
        raise ValueError(f"Expected probs shape ({n}, K), got {p_arr.shape}.")

    eval_labels = list(labels)
    if p_arr.shape[1] != len(eval_labels):
        raise ValueError(
            f"probs has {p_arr.shape[1]} columns, expected {len(eval_labels)} for labels."
        )

    yt = np.asarray(list(y_true), dtype=object)
    aps: list[float] = []
    for k, cls in enumerate(eval_labels):
        y_bin = (yt == cls).astype(np.int64)
        if np.any(y_bin == 1):
            aps.append(_binary_average_precision(y_bin, p_arr[:, k]))
    return float(np.mean(aps)) if aps else 0.0


def ece(
    y_true: Sequence[Any],
    probs: np.ndarray | Sequence[Sequence[float]],
    *,
    n_bins: int = 15,
    labels: Sequence[Any] = DEFAULT_LABELS,
    return_bins: bool = False,
) -> float | tuple[float, list[dict[str, float]]]:
    """Compute 15-bin Expected Calibration Error (ECE) on predicted class confidences.

    Binning convention (documented for hand verification):
      - Confidence = max_k P(y=k | x), predicted class = labels[argmax_k P(y=k | x)].
      - M = `n_bins` (default 15) equal-width bins across [0.0, 1.0]:
        bin 0 covers [0.0, 1/M] inclusive; bin m (m >= 1) covers (m/M, (m+1)/M].
      - ECE = sum_m (|B_m| / N) * |accuracy(B_m) - avg_confidence(B_m)|.
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")
    n = len(y_true)
    if n == 0:
        return (0.0, []) if return_bins else 0.0

    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] != n or p_arr.shape[1] != len(labels):
        raise ValueError(f"Expected probs shape ({n}, {len(labels)}), got {p_arr.shape}.")

    yt = np.asarray(list(y_true), dtype=object)
    pred_idx = np.argmax(p_arr, axis=1)
    y_pred = np.asarray([labels[i] for i in pred_idx], dtype=object)
    confidences = np.clip(np.max(p_arr, axis=1), 0.0, 1.0)
    correct = (y_pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total_ece = 0.0
    bin_stats: list[dict[str, float]] = []
    for m in range(n_bins):
        lo, hi = float(edges[m]), float(edges[m + 1])
        if m == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_m = float(np.mean(correct[mask]))
            conf_m = float(np.mean(confidences[mask]))
            total_ece += (cnt / n) * abs(acc_m - conf_m)
        else:
            acc_m = 0.0
            conf_m = 0.0
        bin_stats.append(
            {
                "bin": float(m),
                "low": lo,
                "high": hi,
                "count": float(cnt),
                "accuracy": acc_m,
                "confidence": conf_m,
            }
        )

    ece_val = float(total_ece)
    return (ece_val, bin_stats) if return_bins else ece_val


def brier(
    y_true: Sequence[Any],
    probs: np.ndarray | Sequence[Sequence[float]],
    *,
    labels: Sequence[Any] = DEFAULT_LABELS,
) -> float:
    """Compute multi-class Brier score: mean_i sum_k (p_{i,k} - 1[y_i == k])^2 (in [0, 2])."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] != n or p_arr.shape[1] != len(labels):
        raise ValueError(f"Expected probs shape ({n}, {len(labels)}), got {p_arr.shape}.")

    idx_map = {lbl: k for k, lbl in enumerate(labels)}
    one_hot = np.zeros_like(p_arr, dtype=np.float64)
    for i, val in enumerate(y_true):
        if val not in idx_map:
            raise ValueError(f"Unknown label {val!r} not in {labels}.")
        one_hot[i, idx_map[val]] = 1.0
    return float(np.mean(np.sum(np.square(p_arr - one_hot), axis=1)))


def coverage(abstained: Sequence[bool]) -> float:
    """Compute fraction of accepted (non-abstained) predictions in [0, 1]."""
    n = len(abstained)
    if n == 0:
        return 0.0
    arr = np.asarray(abstained, dtype=bool)
    return float(np.mean(~arr))


def selective_risk(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    abstained: Sequence[bool],
) -> float:
    """Compute error rate conditioned on accepted (non-abstained) samples; 0.0 if empty."""
    if not (len(y_true) == len(y_pred) == len(abstained)):
        raise ValueError("y_true, y_pred, and abstained must have equal length.")
    if len(y_true) == 0:
        return 0.0
    acc_mask = ~np.asarray(abstained, dtype=bool)
    n_accepted = int(np.sum(acc_mask))
    if n_accepted == 0:
        return 0.0
    yt = np.asarray(list(y_true), dtype=object)[acc_mask]
    yp = np.asarray(list(y_pred), dtype=object)[acc_mask]
    return float(np.mean(yt != yp))


def retention(failed_metric: float, complete_metric: float) -> float:
    """Compute metric retention under sensor failure: failed_metric / complete_metric."""
    if complete_metric <= 0.0:
        return 0.0
    return float(failed_metric / complete_metric)


def risk_coverage_curve(
    y_true: Sequence[Any],
    probs: np.ndarray | Sequence[Sequence[float]],
    *,
    confidence: Sequence[float] | None = None,
    labels: Sequence[Any] = DEFAULT_LABELS,
    n_thresholds: int | None = None,
) -> list[tuple[float, float]]:
    """Compute sorted `(coverage, selective_risk)` points across confidence thresholds."""
    n = len(y_true)
    if n == 0:
        return []
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] != n or p_arr.shape[1] != len(labels):
        raise ValueError(f"Expected probs shape ({n}, {len(labels)}), got {p_arr.shape}.")

    pred_idx = np.argmax(p_arr, axis=1)
    y_pred = [labels[i] for i in pred_idx]
    conf_arr = (
        np.asarray(list(confidence), dtype=np.float64)
        if confidence is not None
        else np.max(p_arr, axis=1)
    )
    if len(conf_arr) != n:
        raise ValueError("confidence length must match y_true length.")

    unique_confs = np.sort(np.unique(conf_arr))
    if n_thresholds is not None and len(unique_confs) > n_thresholds:
        idx = np.linspace(0, len(unique_confs) - 1, num=n_thresholds, dtype=int)
        thresholds = unique_confs[idx]
    else:
        thresholds = unique_confs

    by_cov: dict[float, float] = {}
    for tau in thresholds:
        abstained = conf_arr < float(tau)
        cov = round(coverage(abstained), 6)
        if cov <= 0.0:
            continue
        risk = round(selective_risk(y_true, y_pred, abstained), 6)
        by_cov[cov] = risk
    return sorted(by_cov.items(), key=lambda kv: kv[0])
