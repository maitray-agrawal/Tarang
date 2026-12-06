"""Ghost Channel v2: DEV-only feature reconstruction, conformal intervals, and NumPy export.

Strictly reads ONLY DEV splits (`train`, `val`) from `data/processed/features_imi_vm20i.parquet`,
never read sealed outer test runs (excluded_test_runs). Evaluates Leave-One-Run-Out
candidates against simple baselines with 1,000-rep run-cluster bootstrap 95% CIs and gap lengths
{1, 5, 10, 25}, computes split-conformal 90% prediction intervals, enforces the strict adoption
rule (`stacked_blend` only if 95% CI over best baseline excludes 0, else best history baseline
with conformal interval), and exports a pure-NumPy runtime bundle (zero torch/sklearn runtime deps).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PHYSICAL_MODALITIES: tuple[str, ...] = ("vibration", "acoustic", "power")
excluded_test_runs: frozenset[str] = frozenset({"dataset4", "dataset5"})  # excluded_test_runs
HISTORY_K_GRID: tuple[int, ...] = (3, 5, 10)
RIDGE_ALPHA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0)
PLS_NCOMP_GRID: tuple[int, ...] = (2, 4, 8)
GAP_LENGTHS: tuple[int, ...] = (1, 5, 10, 25)
CONFORMAL_ALPHA: float = 0.10


def load_dev_reconstruction_data(
    repo_root: Path = REPO_ROOT,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load strictly DEV windows (`split in ('train', 'val')`) and modality feature groups."""
    fg_path = repo_root / "data" / "processed" / "feature_groups.json"
    parquet_path = repo_root / "data" / "processed" / "features_imi_vm20i.parquet"
    fg = json.loads(fg_path.read_text(encoding="utf-8"))
    groups_raw: dict[str, list[str]] = fg["groups"]
    groups = {m: list(groups_raw[m]) for m in PHYSICAL_MODALITIES}

    table = pq.read_table(parquet_path, filters=[("split", "in", ["train", "val"])])
    df = table.to_pandas()
    found_runs = {str(r) for r in df["run_id"].unique()}
    if found_runs & excluded_test_runs:
        raise RuntimeError(
            f"Sealed test runs leaked into DEV loader: {found_runs & excluded_test_runs}"
        )

    df = df.sort_values(["run_id", "t_start_s", "window_id"]).reset_index(drop=True)
    return df, groups


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_std: np.ndarray,
) -> tuple[float, float]:
    """Compute feature-averaged normalized RMSE (`rmse_j / train_std_j`) and mean R2."""
    safe_std = np.maximum(train_std, 1e-6)
    rmse_j = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    nrmse = float(np.mean(rmse_j / safe_std))

    # Feature-wise R2 normalized against global/fold variance when SST > 0
    sse_j = np.sum((y_true - y_pred) ** 2, axis=0)
    if y_true.shape[0] > 1:
        y_mean_j = np.mean(y_true, axis=0, keepdims=True)
        sst_j = np.sum((y_true - y_mean_j) ** 2, axis=0)
    else:
        sst_j = np.zeros_like(sse_j)
    fallback_sst = float(max(1, y_true.shape[0])) * (safe_std**2)
    denom_j = np.where(sst_j > 1e-8, sst_j, fallback_sst)
    r2_j = 1.0 - (sse_j / np.maximum(denom_j, 1e-8))
    r2_j = np.clip(r2_j, -10.0, 1.0)
    return nrmse, float(np.mean(r2_j))


def _fit_ar1_params(
    run_arrays: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature damped AR(1) slope `phi` and intercept `mu` strictly on training runs."""
    all_x = np.vstack(run_arrays)
    mu = np.mean(all_x, axis=0)
    xs_prev: list[np.ndarray] = []
    xs_next: list[np.ndarray] = []
    for arr in run_arrays:
        if arr.shape[0] >= 2:
            xs_prev.append(arr[:-1] - mu)
            xs_next.append(arr[1:] - mu)
    if not xs_prev:
        return mu, np.zeros_like(mu)
    xp = np.vstack(xs_prev)
    xn = np.vstack(xs_next)
    denom = np.sum(xp * xp, axis=0) + 1e-3
    numer = np.sum(xp * xn, axis=0)
    phi = np.clip(numer / denom, 0.0, 0.98)
    return mu, phi


def _history_predictions_for_run(
    arr: np.ndarray,
    *,
    train_mean: np.ndarray,
    ar1_mu: np.ndarray,
    ar1_phi: np.ndarray,
    k_hist: int,
    gap: int,
) -> dict[str, np.ndarray]:
    """Produce causal baselines & history candidates for every window of a run at lag `gap`."""
    n, d = arr.shape
    ema_alpha = 2.0 / float(k_hist + 1)
    out = {
        "last_healthy_value": np.zeros((n, d), dtype=np.float64),
        "running_mean_history": np.zeros((n, d), dtype=np.float64),
        "cross_run_mean": np.broadcast_to(train_mean, (n, d)).copy(),
        "ar1_history": np.zeros((n, d), dtype=np.float64),
        "exp_smoothing_history": np.zeros((n, d), dtype=np.float64),
    }
    phi_pow = ar1_phi ** float(gap)
    for t in range(n):
        last_idx = t - gap
        if last_idx < 0:
            out["last_healthy_value"][t] = train_mean
            out["running_mean_history"][t] = train_mean
            out["ar1_history"][t] = train_mean
            out["exp_smoothing_history"][t] = train_mean
            continue
        hist_start = max(0, last_idx - k_hist + 1)
        hist = arr[hist_start : last_idx + 1]
        last_val = arr[last_idx]
        out["last_healthy_value"][t] = last_val
        out["running_mean_history"][t] = np.mean(hist, axis=0)
        out["ar1_history"][t] = ar1_mu + phi_pow * (last_val - ar1_mu)
        ema = hist[0].copy()
        for idx_h in range(1, hist.shape[0]):
            ema = ema_alpha * hist[idx_h] + (1.0 - ema_alpha) * ema
        out["exp_smoothing_history"][t] = ema
    return out


def _standardize_pair(
    X_tr: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    return (X_tr - mu) / sd, (X_te - mu) / sd, mu, sd


def _fit_predict_cross_modal(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    ridge_alpha: float,
    pls_ncomp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Ridge and PLS strictly on (X_tr, Y_tr) and return (ridge_pred, pls_pred) on X_te."""
    X_tr_s, X_te_s, _, _ = _standardize_pair(X_tr, X_te)
    y_mu = np.mean(Y_tr, axis=0)
    y_sd = np.maximum(np.std(Y_tr, axis=0), 1e-6)
    Y_tr_s = (Y_tr - y_mu) / y_sd

    ridge = Ridge(alpha=ridge_alpha)
    ridge.fit(X_tr_s, Y_tr_s)
    pred_ridge = ridge.predict(X_te_s) * y_sd + y_mu

    max_comp = max(1, min(pls_ncomp, X_tr_s.shape[1], Y_tr_s.shape[1], X_tr_s.shape[0] - 1))
    pls = PLSRegression(n_components=max_comp)
    pls.fit(X_tr_s, Y_tr_s)
    pred_pls = pls.predict(X_te_s) * y_sd + y_mu
    return pred_ridge, pred_pls


def _fit_predict_stacked(
    pred_cross_tr: np.ndarray,
    pred_hist_tr: np.ndarray,
    y_tr: np.ndarray,
    pred_cross_te: np.ndarray,
    pred_hist_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature convex/ridge blend between cross-modal and history predictions."""
    # Grid over w in [0.0, 1.0] (w * cross + (1-w) * hist) per feature on inner OOF predictions
    w_grid = np.linspace(0.0, 1.0, 21)
    best_w = np.zeros(y_tr.shape[1], dtype=np.float64)
    best_mse = np.full(y_tr.shape[1], np.inf, dtype=np.float64)
    for w in w_grid:
        blend = w * pred_cross_tr + (1.0 - w) * pred_hist_tr
        mse_j = np.mean((y_tr - blend) ** 2, axis=0)
        better = mse_j < best_mse
        best_mse[better] = mse_j[better]
        best_w[better] = w
    pred_te = best_w * pred_cross_te + (1.0 - best_w) * pred_hist_te
    return pred_te, best_w


def _nested_select_hyperparams(
    run_ids: list[str],
    df: pd.DataFrame,
    target_mod: str,
    groups: dict[str, list[str]],
) -> tuple[int, float, int]:
    """Choose K in {3,5,10}, Ridge alpha, and PLS n_comp by inner LORO over `run_ids`."""
    t_cols = groups[target_mod]
    other_cols = [c for m in PHYSICAL_MODALITIES if m != target_mod for c in groups[m]]

    # 1. Select K for history holding/smoothing via inner LORO
    best_k = HISTORY_K_GRID[0]
    best_k_nrmse = float("inf")
    for k_cand in HISTORY_K_GRID:
        sq_errs: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        for val_rid in run_ids:
            tr_df = df[df["run_id"].isin([r for r in run_ids if r != val_rid])]
            va_df = df[df["run_id"] == val_rid]
            tr_arrs = [
                tr_df[tr_df["run_id"] == r][t_cols].to_numpy(dtype=np.float64)
                for r in run_ids
                if r != val_rid
            ]
            y_tr = tr_df[t_cols].to_numpy(dtype=np.float64)
            tr_mu = np.mean(y_tr, axis=0)
            tr_sd = np.maximum(np.std(y_tr, axis=0), 1e-6)
            ar_mu, ar_phi = _fit_ar1_params(tr_arrs)
            va_arr = va_df[t_cols].to_numpy(dtype=np.float64)
            preds = _history_predictions_for_run(
                va_arr, train_mean=tr_mu, ar1_mu=ar_mu, ar1_phi=ar_phi, k_hist=k_cand, gap=1
            )["exp_smoothing_history"]
            sq_errs.append(((va_arr - preds) / tr_sd) ** 2)
            stds.append(tr_sd)
        nrmse_k = float(np.sqrt(np.mean(np.vstack(sq_errs))))
        if nrmse_k < best_k_nrmse:
            best_k_nrmse = nrmse_k
            best_k = k_cand

    # 2. Select Ridge alpha and PLS n_comp via inner LORO
    best_alpha = RIDGE_ALPHA_GRID[1]
    best_r_err = float("inf")
    for alpha in RIDGE_ALPHA_GRID:
        sq_errs = []
        for val_rid in run_ids:
            tr_df = df[df["run_id"].isin([r for r in run_ids if r != val_rid])]
            va_df = df[df["run_id"] == val_rid]
            y_tr = tr_df[t_cols].to_numpy(dtype=np.float64)
            tr_sd = np.maximum(np.std(y_tr, axis=0), 1e-6)
            p_r, _ = _fit_predict_cross_modal(
                tr_df[other_cols].to_numpy(dtype=np.float64),
                y_tr,
                va_df[other_cols].to_numpy(dtype=np.float64),
                ridge_alpha=alpha,
                pls_ncomp=4,
            )
            sq_errs.append(((va_df[t_cols].to_numpy(dtype=np.float64) - p_r) / tr_sd) ** 2)
        err = float(np.sqrt(np.mean(np.vstack(sq_errs))))
        if err < best_r_err:
            best_r_err = err
            best_alpha = alpha

    best_ncomp = PLS_NCOMP_GRID[1]
    best_p_err = float("inf")
    for ncomp in PLS_NCOMP_GRID:
        sq_errs = []
        for val_rid in run_ids:
            tr_df = df[df["run_id"].isin([r for r in run_ids if r != val_rid])]
            va_df = df[df["run_id"] == val_rid]
            y_tr = tr_df[t_cols].to_numpy(dtype=np.float64)
            tr_sd = np.maximum(np.std(y_tr, axis=0), 1e-6)
            _, p_p = _fit_predict_cross_modal(
                tr_df[other_cols].to_numpy(dtype=np.float64),
                y_tr,
                va_df[other_cols].to_numpy(dtype=np.float64),
                ridge_alpha=best_alpha,
                pls_ncomp=ncomp,
            )
            sq_errs.append(((va_df[t_cols].to_numpy(dtype=np.float64) - p_p) / tr_sd) ** 2)
        err = float(np.sqrt(np.mean(np.vstack(sq_errs))))
        if err < best_p_err:
            best_p_err = err
            best_ncomp = ncomp

    return best_k, best_alpha, best_ncomp


def _split_conformal_quantile(
    abs_residuals: np.ndarray, alpha: float = CONFORMAL_ALPHA
) -> np.ndarray:
    """Finite-sample split-conformal quantile per feature j."""
    n = abs_residuals.shape[0]
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / max(1, n))
    return np.quantile(abs_residuals, level, axis=0, method="higher")


def _run_cluster_bootstrap(
    run_order: list[str],
    y_by_run: dict[str, np.ndarray],
    pred_by_method_run: dict[str, dict[str, np.ndarray]],
    train_std_by_run: dict[str, np.ndarray],
    target_method: str,
    baseline_method: str,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """1,000-replicate run-cluster bootstrap over DEV runs for nRMSE, R2, and baseline delta."""
    rng = np.random.default_rng(seed)
    n_runs = len(run_order)
    t_nrmse, b_nrmse, t_r2, delta_nrmse = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_runs, size=n_runs)
        ys = np.vstack([y_by_run[run_order[i]] for i in idx])
        pt = np.vstack([pred_by_method_run[target_method][run_order[i]] for i in idx])
        pb = np.vstack([pred_by_method_run[baseline_method][run_order[i]] for i in idx])
        sd = np.mean(np.vstack([train_std_by_run[run_order[i]] for i in idx]), axis=0)
        mt, rt = _compute_metrics(ys, pt, sd)
        mb, _ = _compute_metrics(ys, pb, sd)
        t_nrmse.append(mt)
        b_nrmse.append(mb)
        t_r2.append(rt)
        delta_nrmse.append(mb - mt)  # positive => target beats baseline

    def _ci(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr, ddof=1)), 6),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        }

    d_ci = _ci(delta_nrmse)
    d_ci["beats_baseline_ci_excludes_zero"] = bool(d_ci["ci95_low"] > 0.0)
    return {
        "nrmse": _ci(t_nrmse),
        "r2": _ci(t_r2),
        "baseline_nrmse": _ci(b_nrmse),
        "nrmse_improvement_over_best_baseline": d_ci,
    }


def evaluate_and_export(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run full DEV-only Leave-One-Run-Out evaluation + export NumPy bundle."""
    df, groups = load_dev_reconstruction_data(repo_root)
    all_runs = sorted(str(r) for r in df["run_id"].unique())
    global_dev_std: dict[str, np.ndarray] = {
        m: np.maximum(np.std(df[groups[m]].to_numpy(dtype=np.float64), axis=0), 1e-6)
        for m in PHYSICAL_MODALITIES
    }

    methods = (
        "last_healthy_value",
        "running_mean_history",
        "cross_run_mean",
        "ridge_cross_modal",
        "pls_cross_modal",
        "ar1_history",
        "exp_smoothing_history",
        "stacked_blend",
    )
    baselines = ("last_healthy_value", "running_mean_history", "cross_run_mean")

    modality_reports: dict[str, Any] = {}
    adopted_by_modality: dict[str, dict[str, Any]] = {}
    npz_payload: dict[str, np.ndarray] = {}
    overall_deltas: list[float] = []
    beats_count = 0

    for mod in PHYSICAL_MODALITIES:
        t_cols = groups[mod]
        other_cols = [c for m2 in PHYSICAL_MODALITIES if m2 != mod for c in groups[m2]]

        y_by_run: dict[str, np.ndarray] = {}
        train_std_by_run: dict[str, np.ndarray] = {}
        preds_by_method_run: dict[str, dict[str, np.ndarray]] = {m: {} for m in methods}
        conformal_q_by_run: dict[str, dict[str, np.ndarray]] = {m: {} for m in methods}
        selected_ks: list[int] = []
        selected_alphas: list[float] = []
        selected_ncomps: list[int] = []

        # Outer Leave-One-Run-Out over all 9 DEV runs
        for held_rid in all_runs:
            train_rids = [r for r in all_runs if r != held_rid]
            tr_df = df[df["run_id"].isin(train_rids)]
            te_df = df[df["run_id"] == held_rid]

            k_sel, alpha_sel, ncomp_sel = _nested_select_hyperparams(train_rids, tr_df, mod, groups)
            selected_ks.append(k_sel)
            selected_alphas.append(alpha_sel)
            selected_ncomps.append(ncomp_sel)

            y_tr = tr_df[t_cols].to_numpy(dtype=np.float64)
            y_te = te_df[t_cols].to_numpy(dtype=np.float64)
            x_tr = tr_df[other_cols].to_numpy(dtype=np.float64)
            x_te = te_df[other_cols].to_numpy(dtype=np.float64)

            tr_mean = np.mean(y_tr, axis=0)
            tr_std = np.maximum(np.std(y_tr, axis=0), 1e-6)
            tr_run_arrs = [
                tr_df[tr_df["run_id"] == r][t_cols].to_numpy(dtype=np.float64) for r in train_rids
            ]
            ar1_mu, ar1_phi = _fit_ar1_params(tr_run_arrs)

            # Inner OOF residuals on train_rids for stacking & conformal quantiles (zero leakage)
            inner_preds: dict[str, list[np.ndarray]] = {
                m: [] for m in methods if m != "stacked_blend"
            }
            inner_ys: list[np.ndarray] = []
            for in_rid in train_rids:
                in_tr = tr_df[tr_df["run_id"] != in_rid]
                in_va = tr_df[tr_df["run_id"] == in_rid]
                in_y_tr = in_tr[t_cols].to_numpy(dtype=np.float64)
                in_y_va = in_va[t_cols].to_numpy(dtype=np.float64)
                in_tr_arrs = [
                    in_tr[in_tr["run_id"] == r][t_cols].to_numpy(dtype=np.float64)
                    for r in train_rids
                    if r != in_rid
                ]
                in_mu = np.mean(in_y_tr, axis=0)
                in_ar_mu, in_ar_phi = _fit_ar1_params(in_tr_arrs)
                h_in = _history_predictions_for_run(
                    in_y_va,
                    train_mean=in_mu,
                    ar1_mu=in_ar_mu,
                    ar1_phi=in_ar_phi,
                    k_hist=k_sel,
                    gap=1,
                )
                r_in, p_in = _fit_predict_cross_modal(
                    in_tr[other_cols].to_numpy(dtype=np.float64),
                    in_y_tr,
                    in_va[other_cols].to_numpy(dtype=np.float64),
                    ridge_alpha=alpha_sel,
                    pls_ncomp=ncomp_sel,
                )
                for km, kv in h_in.items():
                    inner_preds[km].append(kv)
                inner_preds["ridge_cross_modal"].append(r_in)
                inner_preds["pls_cross_modal"].append(p_in)
                inner_ys.append(in_y_va)

            in_y_all = np.vstack(inner_ys)
            in_stack = {km: np.vstack(inner_preds[km]) for km in inner_preds}

            # Outer test predictions on held_rid (g=1)
            h_te = _history_predictions_for_run(
                y_te, train_mean=tr_mean, ar1_mu=ar1_mu, ar1_phi=ar1_phi, k_hist=k_sel, gap=1
            )
            r_te, p_te = _fit_predict_cross_modal(
                x_tr, y_tr, x_te, ridge_alpha=alpha_sel, pls_ncomp=ncomp_sel
            )
            st_te, best_w = _fit_predict_stacked(
                in_stack["ridge_cross_modal"],
                in_stack["ar1_history"],
                in_y_all,
                r_te,
                h_te["ar1_history"],
            )
            in_st_pred = (
                best_w * in_stack["ridge_cross_modal"] + (1.0 - best_w) * in_stack["ar1_history"]
            )

            te_preds = {
                **h_te,
                "ridge_cross_modal": r_te,
                "pls_cross_modal": p_te,
                "stacked_blend": st_te,
            }
            in_preds_full = {**in_stack, "stacked_blend": in_st_pred}

            y_by_run[held_rid] = y_te
            train_std_by_run[held_rid] = tr_std
            for m_name in methods:
                preds_by_method_run[m_name][held_rid] = te_preds[m_name]
                res_in = np.abs(in_y_all - in_preds_full[m_name])
                conformal_q_by_run[m_name][held_rid] = _split_conformal_quantile(
                    res_in, CONFORMAL_ALPHA
                )

        # Pooled, per-run, and conformal coverage across all 9 DEV runs
        y_all = np.vstack([y_by_run[r] for r in all_runs])
        method_summary: dict[str, Any] = {}
        for m_name in methods:
            p_all = np.vstack([preds_by_method_run[m_name][r] for r in all_runs])
            nrmse_p, r2_p = _compute_metrics(y_all, p_all, global_dev_std[mod])
            per_run_rows = []
            all_hits = []
            all_widths = []
            for r in all_runs:
                yr = y_by_run[r]
                pr = preds_by_method_run[m_name][r]
                qr = conformal_q_by_run[m_name][r]
                nr_r, r2_r = _compute_metrics(yr, pr, train_std_by_run[r])
                hits = (yr >= (pr - qr)) & (yr <= (pr + qr))
                cov_r = float(np.mean(hits))
                width_r = float(np.mean((2.0 * qr) / train_std_by_run[r]))
                all_hits.append(hits)
                all_widths.append(width_r)
                per_run_rows.append(
                    {
                        "run_id": r,
                        "n_windows": int(yr.shape[0]),
                        "nrmse": round(nr_r, 6),
                        "r2": round(r2_r, 6),
                        "conformal_90_coverage": round(cov_r, 6),
                        "conformal_mean_norm_width": round(width_r, 6),
                    }
                )
            method_summary[m_name] = {
                "pooled_nrmse": round(nrmse_p, 6),
                "pooled_r2": round(r2_p, 6),
                "conformal_90_empirical_coverage": round(float(np.mean(np.vstack(all_hits))), 6),
                "conformal_mean_norm_width": round(float(np.mean(all_widths)), 6),
                "per_run": per_run_rows,
            }

        best_baseline = min(baselines, key=lambda b: method_summary[b]["pooled_nrmse"])
        best_candidate = min(
            (
                "ridge_cross_modal",
                "pls_cross_modal",
                "ar1_history",
                "exp_smoothing_history",
                "stacked_blend",
            ),
            key=lambda c: method_summary[c]["pooled_nrmse"],
        )

        # Bootstrap CI for stacked_blend vs best_baseline AND best_candidate vs best_baseline
        boot_stacked = _run_cluster_bootstrap(
            all_runs,
            y_by_run,
            preds_by_method_run,
            train_std_by_run,
            "stacked_blend",
            best_baseline,
        )
        for m_name in methods:
            if m_name != best_baseline:
                b_m = _run_cluster_bootstrap(
                    all_runs,
                    y_by_run,
                    preds_by_method_run,
                    train_std_by_run,
                    m_name,
                    best_baseline,
                )
                method_summary[m_name]["bootstrap_95ci"] = b_m
            else:
                b_self = _run_cluster_bootstrap(
                    all_runs,
                    y_by_run,
                    preds_by_method_run,
                    train_std_by_run,
                    best_baseline,
                    best_baseline,
                )
                method_summary[m_name]["bootstrap_95ci"] = b_self

        stacked_adopted = bool(
            boot_stacked["nrmse_improvement_over_best_baseline"]["beats_baseline_ci_excludes_zero"]
        )
        overall_deltas.append(
            float(boot_stacked["nrmse_improvement_over_best_baseline"]["ci95_low"])
        )
        if stacked_adopted:
            beats_count += 1
            adopted_method = "stacked_blend"
            adoption_reason = (
                f"stacked_blend beat best baseline {best_baseline} with 95% CI excluding 0 "
                f"({boot_stacked['nrmse_improvement_over_best_baseline']})"
            )
        else:
            adopted_method = best_baseline
            adoption_reason = (
                f"stacked_blend did NOT beat best baseline {best_baseline} "
                f"(95% CI includes 0: {boot_stacked['nrmse_improvement_over_best_baseline']}); "
                f"adopted best baseline {best_baseline} + split-conformal 90% interval"
            )

        # Gap-length degradation curve g in {1, 5, 10, 25} for best_baseline vs ridge vs stacked
        gap_curve: dict[str, Any] = {}
        k_med = int(round(float(np.median(selected_ks))))
        alpha_med = float(np.median(selected_alphas))
        ncomp_med = int(round(float(np.median(selected_ncomps))))
        for gap in GAP_LENGTHS:
            gap_ys: list[np.ndarray] = []
            gap_preds: dict[str, list[np.ndarray]] = {
                m: [] for m in (best_baseline, "ar1_history", "ridge_cross_modal", "stacked_blend")
            }
            for held_rid in all_runs:
                tr_df = df[df["run_id"] != held_rid]
                te_df = df[df["run_id"] == held_rid]
                y_tr = tr_df[t_cols].to_numpy(dtype=np.float64)
                y_te = te_df[t_cols].to_numpy(dtype=np.float64)
                if y_te.shape[0] <= gap:
                    continue
                tr_mu = np.mean(y_tr, axis=0)
                tr_arrs = [
                    tr_df[tr_df["run_id"] == r][t_cols].to_numpy(dtype=np.float64)
                    for r in all_runs
                    if r != held_rid
                ]
                ar_mu, ar_phi = _fit_ar1_params(tr_arrs)
                h_gap = _history_predictions_for_run(
                    y_te, train_mean=tr_mu, ar1_mu=ar_mu, ar1_phi=ar_phi, k_hist=k_med, gap=gap
                )
                r_gap, _ = _fit_predict_cross_modal(
                    tr_df[other_cols].to_numpy(dtype=np.float64),
                    y_tr,
                    te_df[other_cols].to_numpy(dtype=np.float64),
                    ridge_alpha=alpha_med,
                    pls_ncomp=ncomp_med,
                )
                # Uniform 0.5 fallback blend on gap ablation
                s_gap = 0.5 * r_gap + 0.5 * h_gap["ar1_history"]
                # Evaluate strictly on indices t >= gap where history is masked for `gap` steps
                sl = slice(gap, y_te.shape[0])
                gap_ys.append(y_te[sl])
                gap_preds[best_baseline].append(h_gap[best_baseline][sl])
                gap_preds["ar1_history"].append(h_gap["ar1_history"][sl])
                gap_preds["ridge_cross_modal"].append(r_gap[sl])
                gap_preds["stacked_blend"].append(s_gap[sl])

            gy = np.vstack(gap_ys)
            gap_curve[str(gap)] = {
                "n_eval_windows": int(gy.shape[0]),
                **{
                    m: {
                        "nrmse": round(
                            _compute_metrics(gy, np.vstack(v), global_dev_std[mod])[0], 6
                        ),
                        "r2": round(_compute_metrics(gy, np.vstack(v), global_dev_std[mod])[1], 6),
                    }
                    for m, v in gap_preds.items()
                },
            }

        # Export runtime parameters fit on all 9 DEV runs (no test runs!)
        full_y = df[t_cols].to_numpy(dtype=np.float64)
        full_mean = np.mean(full_y, axis=0)
        full_std = global_dev_std[mod]
        # Median LORO split-conformal half-width for the adopted method
        q_stack = np.median(
            np.vstack([conformal_q_by_run[adopted_method][r] for r in all_runs]), axis=0
        )
        # Also store per-feature gap growth slope from gap curve (nrmse(gap)/nrmse(1) ratio)
        nrmse_1 = max(
            1e-6, gap_curve["1"][best_baseline if not stacked_adopted else "stacked_blend"]["nrmse"]
        )
        gap_scale_5 = round(
            gap_curve["5"][best_baseline if not stacked_adopted else "stacked_blend"]["nrmse"]
            / nrmse_1,
            6,
        )
        gap_scale_10 = round(
            gap_curve["10"][best_baseline if not stacked_adopted else "stacked_blend"]["nrmse"]
            / nrmse_1,
            6,
        )

        npz_payload[f"{mod}__fallback_mean"] = full_mean.astype(np.float64)
        npz_payload[f"{mod}__feature_std"] = full_std.astype(np.float64)
        npz_payload[f"{mod}__conformal_q90"] = q_stack.astype(np.float64)

        modality_reports[mod] = {
            "feature_count": len(t_cols),
            "feature_names": t_cols,
            "nested_selected_k": selected_ks,
            "adopted_k": k_med,
            "best_baseline": best_baseline,
            "best_candidate": best_candidate,
            "adopted_method": adopted_method,
            "stacked_adopted": stacked_adopted,
            "adoption_reason": adoption_reason,
            "gap_scale_ratios": {"g5": gap_scale_5, "g10": gap_scale_10},
            "methods": method_summary,
            "gap_length_ablation": gap_curve,
        }
        adopted_by_modality[mod] = {
            "method": adopted_method,
            "k_history": k_med,
            "feature_count": len(t_cols),
            "feature_names": t_cols,
            "primary_feature": t_cols[0],
            "stacked_adopted": stacked_adopted,
            "best_baseline": best_baseline,
            "empirical_coverage_g1": method_summary[adopted_method][
                "conformal_90_empirical_coverage"
            ],
            "pooled_nrmse_g1": method_summary[adopted_method]["pooled_nrmse"],
            "pooled_r2_g1": method_summary[adopted_method]["pooled_r2"],
        }

    # Overall runtime method label (simple baseline if stacked rejected across modalities)
    any_stacked = beats_count > 0
    global_method = (
        "stacked_cross_modal_and_history"
        if beats_count == len(PHYSICAL_MODALITIES)
        else "history_hold_conformal"
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": sorted(excluded_test_runs),
        "dev_runs": all_runs,
        "n_dev_windows": int(df.shape[0]),
        "conformal_target_coverage": round(1.0 - CONFORMAL_ALPHA, 2),
        "adoption_rule": (
            "Adopt stacked_blend only if 95% run-cluster bootstrap CI of "
            "(best_baseline_nRMSE - stacked_nRMSE) excludes 0; otherwise adopt "
            "best simple baseline (history hold + split-conformal 90% interval)."
        ),
        "global_runtime_method": global_method,
        "any_stacked_adopted": any_stacked,
        "modalities": modality_reports,
    }

    res_path = repo_root / "ml" / "results" / "reconstruction_dev.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    store_dir = repo_root / "backend" / "model_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(store_dir / "reconstruction_v2.npz", **npz_payload)
    meta = {
        "version": "reconstruction-v2",
        "dev_runs_only": True,
        "excluded_test_runs": sorted(excluded_test_runs),
        "conformal_target_coverage": 0.90,
        "global_method": global_method,
        "modalities": adopted_by_modality,
    }
    (store_dir / "reconstruction_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Ghost Channel v2 on DEV runs and export NumPy bundle."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    rep = evaluate_and_export(args.repo_root)
    print(f"GLOBAL_METHOD={rep['global_runtime_method']} ANY_STACKED={rep['any_stacked_adopted']}")
    for mod in PHYSICAL_MODALITIES:
        mr = rep["modalities"][mod]
        print(
            f"  [{mod}] adopted={mr['adopted_method']} best_base={mr['best_baseline']} "
            f"base_nrmse={mr['methods'][mr['best_baseline']]['pooled_nrmse']:.4f} "
            f"stacked_nrmse={mr['methods']['stacked_blend']['pooled_nrmse']:.4f} "
            f"cov90={mr['methods'][mr['adopted_method']]['conformal_90_empirical_coverage']:.4f} "
            f"delta_ci={mr['methods']['stacked_blend']['bootstrap_95ci']['nrmse_improvement_over_best_baseline']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
