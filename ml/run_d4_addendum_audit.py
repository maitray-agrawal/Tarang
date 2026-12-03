"""DEV-only D4-ML-A Addendum audit: monotonicity, shuffle sanity, LORO fragility, ECE shift."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import FoldResidualizedPreprocessor  # noqa: E402
from app.schemas import FailureType  # noqa: E402
from app.sensor_intelligence.signal_dna import SignalDNAModel  # noqa: E402

from ml.baselines import load_dev_inputs  # noqa: E402
from ml.diagnostics.core import _compute_ovr_auroc, _safe_balanced_accuracy  # noqa: E402
from ml.fault_injector import POWER_FAULT_TYPES, corrupt_1d_array  # noqa: E402
from ml.metrics import DEFAULT_LABELS, ece, macro_f1  # noqa: E402
from ml.tarang_trainer import (  # noqa: E402
    DEFAULT_NOISE_CACHE,
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    predict_tarang_scenario,
)


def audit_signal_dna_monotonicity() -> dict[str, Any]:
    """Check Spearman rho <= -0.3 of mean Signal DNA reliability across severities 0..1."""
    dna = SignalDNAModel.load(BACKEND_DIR / "model_store" / "signal_dna.joblib")
    sig_df = pd.read_parquet(BACKEND_DIR / "demo_data" / "signal_store_imi_vm20i.parquet")
    feat_df = pd.read_parquet(BACKEND_DIR / "demo_data" / "features_imi_vm20i.parquet")
    merged = sig_df.merge(
        feat_df[["window_id", "pwr_sample_count", "pwr_gap_ratio"]],
        on="window_id",
        how="left",
    )
    rows = merged.iloc[::5].head(24)
    sevs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rng = np.random.default_rng(7)
    specs = [
        (
            "vibration",
            "vibration_json",
            [
                FailureType.DROPOUT,
                FailureType.INTERMITTENT,
                FailureType.NOISE,
                FailureType.DRIFT,
                FailureType.FLATLINE,
                FailureType.SATURATION,
                FailureType.STALE,
            ],
        ),
        (
            "acoustic",
            "acoustic_json",
            [
                FailureType.DROPOUT,
                FailureType.INTERMITTENT,
                FailureType.NOISE,
                FailureType.DRIFT,
                FailureType.FLATLINE,
                FailureType.SATURATION,
                FailureType.STALE,
            ],
        ),
        ("power", "power_json", list(POWER_FAULT_TYPES)),
    ]

    entries: list[dict[str, Any]] = []
    all_pass = True
    for mod, col, ftypes in specs:
        for ft in ftypes:
            sev_means: list[float] = []
            for s in sevs:
                rels: list[float] = []
                for r in rows.itertuples():
                    arr = np.asarray(json.loads(getattr(r, col)), dtype=np.float64)
                    if s == 0.0:
                        meta = (
                            {
                                "pwr_sample_count": float(r.pwr_sample_count),
                                "pwr_gap_ratio": float(r.pwr_gap_ratio),
                            }
                            if mod == "power"
                            else None
                        )
                        pred = dna.predict_one(mod, arr, meta=meta)
                    elif mod == "power" and ft == FailureType.STALE:
                        pred = dna.predict_one(
                            mod,
                            np.array([]),
                            meta={
                                "is_injected_fault": True,
                                "natural_mtc_gap": False,
                                "pwr_sample_count": 0.0 if s >= 0.4 else 1.0,
                                "pwr_gap_ratio": min(1.0, 0.5 + 0.5 * s),
                                "pwr_time_since_last_sample_s": 1.0 + 4.0 * s,
                            },
                        )
                    else:
                        corr, mr = corrupt_1d_array(arr, fault_type=ft, severity=s, rng=rng)
                        meta = {"is_injected_fault": True, "injected_missing_ratio": float(mr)}
                        if mod == "power":
                            sc = (
                                0.0
                                if ft == FailureType.DROPOUT
                                else max(
                                    0.0,
                                    float(r.pwr_sample_count)
                                    * (1.0 - (s if ft == FailureType.INTERMITTENT else 0.0)),
                                )
                            )
                            meta["pwr_sample_count"] = sc
                            meta["pwr_gap_ratio"] = 1.0 if sc == 0 else max(0.0, 1.0 - sc / 6.86)
                        pred = dna.predict_one(mod, corr, meta=meta)
                    rels.append(float(pred["reliability"]))
                sev_means.append(round(float(np.mean(rels)), 6))
            rho, _ = spearmanr(sevs, sev_means)
            rho_f = round(float(0.0 if np.isnan(rho) else rho), 6)
            passed = bool(rho_f <= -0.3)
            all_pass = all_pass and passed
            entries.append(
                {
                    "modality": mod,
                    "fault_type": ft.value,
                    "spearman_rho": rho_f,
                    "mean_by_severity": sev_means,
                    "pass": passed,
                }
            )
    return {"all_pass": all_pass, "n_pairs": len(entries), "pairs": entries}


def _collect_oof_probs(
    *,
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    cfg: TarangTrainConfig,
    seeds: tuple[int, ...],
    shuffle_train_labels_seed: int | None = None,
) -> dict[str, Any]:
    """Train 5-fold TARANG (optionally w/ within-train-fold shuffled labels) & return OOF probs."""
    scenarios = ("E1", "E2", "E3", "E4")
    active_folds = [f for f in folds if not dev_df[dev_df["run_id"].isin(f["val_runs"])].empty]
    fold_cache: list[dict[str, Any]] = []
    for fold in active_folds:
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_va = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
        prep = FoldResidualizedPreprocessor.fit(
            df_tr, groups, power_linked, ridge_alpha=cfg.ridge_alpha
        )
        x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(df_tr, noise_df, prep, groups)
        x_va_c, x_va_n, s_va = _prepare_noisy_tensors(df_va, noise_df, prep, groups)
        y_tr = df_tr["label"].to_numpy(dtype=object).copy()
        if shuffle_train_labels_seed is not None:
            s_rng = np.random.default_rng(shuffle_train_labels_seed + int(fold["fold"]) * 101)
            s_rng.shuffle(y_tr)
        fold_cache.append(
            {
                "fold": int(fold["fold"]),
                "y_tr": y_tr,
                "y_va": df_va["label"].tolist(),
                "rids_va": df_va["run_id"].astype(str).tolist(),
                "x_tr_c": x_tr_c,
                "x_tr_n": x_tr_n,
                "s_tr": s_tr,
                "x_va_c": x_va_c,
                "x_va_n": x_va_n,
                "s_va": s_va,
            }
        )

    seed_probs: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios}
    ref_y: list[str] = []
    ref_rids: list[str] = []
    for s_idx, seed in enumerate(seeds):
        per_sc = {sc: [] for sc in scenarios}
        for fc in fold_cache:
            model = _train_tarang_fold(
                x_tr_clean=fc["x_tr_c"],
                x_tr_noise=fc["x_tr_n"],
                s_tr=fc["s_tr"],
                y_tr=fc["y_tr"],
                groups=groups,
                cfg=cfg,
                seed=seed + fc["fold"] * 13,
            )
            for sc in scenarios:
                probs, _ = predict_tarang_scenario(
                    model,
                    x_clean=fc["x_va_c"],
                    x_noise=fc["x_va_n"],
                    s_dict=fc["s_va"],
                    scenario=sc,
                )
                per_sc[sc].append(probs)
            if s_idx == 0:
                ref_y.extend(fc["y_va"])
                ref_rids.extend(fc["rids_va"])
        for sc in scenarios:
            seed_probs[sc].append(np.vstack(per_sc[sc]))

    ens_probs = {sc: np.mean(seed_probs[sc], axis=0) for sc in scenarios}
    return {"y_true": ref_y, "run_ids": ref_rids, "probs_by_scenario": ens_probs}


def audit_loro_fragility_and_ece(oof: dict[str, Any]) -> dict[str, Any]:
    """Compute exact LORO headline-metric deltas (flag |delta| > 0.10) & worst-run ECE."""
    y_all = np.asarray(oof["y_true"], dtype=object)
    rids_all = np.asarray(oof["run_ids"], dtype=object)
    unique_runs = sorted(set(rids_all.tolist()))

    out_scen: dict[str, Any] = {}
    flagged_runs: list[dict[str, Any]] = []
    for sc, p_mat in oof["probs_by_scenario"].items():
        preds_all = np.array(
            [DEFAULT_LABELS[int(i)] for i in np.argmax(p_mat, axis=1)], dtype=object
        )
        conf_all = np.max(p_mat, axis=1)
        correct_all = (preds_all == y_all).astype(np.int64)

        pooled_ba = _safe_balanced_accuracy(y_all.tolist(), preds_all.tolist())
        pooled_f1 = macro_f1(y_all.tolist(), preds_all.tolist(), labels=DEFAULT_LABELS)
        pooled_auroc, _ = _compute_ovr_auroc(y_all.tolist(), p_mat, DEFAULT_LABELS)
        pooled_ece = float(ece(y_all.tolist(), p_mat, labels=DEFAULT_LABELS, n_bins=15))

        loro_rows: list[dict[str, Any]] = []
        run_ece_rows: list[dict[str, Any]] = []
        for r in unique_runs:
            keep = rids_all != r
            only_r = ~keep
            yk = y_all[keep].tolist()
            pk = preds_all[keep].tolist()
            ba_k = _safe_balanced_accuracy(yk, pk)
            f1_k = macro_f1(yk, pk, labels=DEFAULT_LABELS)
            au_k, _ = _compute_ovr_auroc(yk, p_mat[keep], DEFAULT_LABELS)

            d_ba = round(float(ba_k - pooled_ba), 6)
            d_f1 = round(float(f1_k - pooled_f1), 6)
            d_au = (
                round(float(au_k - pooled_auroc), 6)
                if (au_k is not None and pooled_auroc is not None)
                else None
            )
            fragile = any(abs(v) > 0.10 for v in (d_ba, d_f1, d_au) if v is not None)
            row = {
                "run_id": r,
                "n_run_windows": int(np.sum(only_r)),
                "ba_without_run": round(ba_k, 6),
                "macro_f1_without_run": round(f1_k, 6),
                "auroc_without_run": round(au_k, 6) if au_k is not None else None,
                "delta_ba": d_ba,
                "delta_macro_f1": d_f1,
                "delta_auroc": d_au,
                "fragile_gt_0_10": fragile,
            }
            loro_rows.append(row)
            if fragile:
                flagged_runs.append({"scenario": sc, **row})

            # Held-out calibration under shift: ECE on this held-out run
            r_ece = float(
                ece(y_all[only_r].tolist(), p_mat[only_r], labels=DEFAULT_LABELS, n_bins=15)
            )
            r_acc = float(np.mean(correct_all[only_r]))
            r_conf = float(np.mean(conf_all[only_r]))
            run_ece_rows.append(
                {
                    "run_id": r,
                    "n_windows": int(np.sum(only_r)),
                    "accuracy": round(r_acc, 6),
                    "mean_confidence": round(r_conf, 6),
                    "ece": round(r_ece, 6),
                }
            )

        worst_run = max(run_ece_rows, key=lambda x: x["ece"])
        out_scen[sc] = {
            "pooled_balanced_accuracy": round(pooled_ba, 6),
            "pooled_macro_f1": round(pooled_f1, 6),
            "pooled_ovr_auroc": round(pooled_auroc, 6) if pooled_auroc is not None else None,
            "pooled_ece_15bin": round(pooled_ece, 6),
            "worst_held_out_run": worst_run,
            "worst_minus_pooled_ece": round(float(worst_run["ece"] - pooled_ece), 6),
            "loro_influence": loro_rows,
            "per_run_ece": run_ece_rows,
        }

    return {
        "flagged_fragile_runs_gt_0_10": flagged_runs,
        "any_fragile_gt_0_10": len(flagged_runs) > 0,
        "by_scenario": out_scen,
    }


def main() -> int:
    t0 = time.perf_counter()
    cfg = TarangTrainConfig(dropout_p=0.2, emb_dim=64, weight_decay=0.01, lr=0.001)
    dev_df, sp_meta, fg_meta = load_dev_inputs(REPO_ROOT / "data" / "processed")
    folds = sp_meta["group_k_folds"]
    groups = fg_meta["groups"]
    power_linked = fg_meta["power_linked_context_columns"]
    noise_df = pd.read_parquet(DEFAULT_NOISE_CACHE)

    print("[audit] 1. Signal DNA monotonicity across all fault types & modalities...", flush=True)
    mono = audit_signal_dna_monotonicity()

    print("[audit] 5. Label-shuffle sanity check (seed=42 real vs shuffled)...", flush=True)
    real_s42 = _collect_oof_probs(
        dev_df=dev_df,
        noise_df=noise_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        cfg=cfg,
        seeds=(42,),
    )
    shuf_s42 = _collect_oof_probs(
        dev_df=dev_df,
        noise_df=noise_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        cfg=cfg,
        seeds=(42,),
        shuffle_train_labels_seed=2026,
    )
    shuffle_cmp: dict[str, Any] = {}
    for sc in ("E1", "E2", "E3", "E4"):
        y_t = real_s42["y_true"]
        p_r = real_s42["probs_by_scenario"][sc]
        p_s = shuf_s42["probs_by_scenario"][sc]
        pr_real = [DEFAULT_LABELS[int(i)] for i in np.argmax(p_r, axis=1)]
        pr_shuf = [DEFAULT_LABELS[int(i)] for i in np.argmax(p_s, axis=1)]
        shuffle_cmp[sc] = {
            "real_bal_acc": round(_safe_balanced_accuracy(y_t, pr_real), 6),
            "real_macro_f1": round(macro_f1(y_t, pr_real, labels=DEFAULT_LABELS), 6),
            "shuffled_bal_acc": round(_safe_balanced_accuracy(y_t, pr_shuf), 6),
            "shuffled_macro_f1": round(macro_f1(y_t, pr_shuf, labels=DEFAULT_LABELS), 6),
            "shuffled_at_or_below_uniform_null": bool(
                _safe_balanced_accuracy(y_t, pr_shuf) <= 0.3660
            ),
        }

    print("[audit] 6 & 7. 5-seed LORO fragility & calibration-under-shift ECE...", flush=True)
    oof5 = _collect_oof_probs(
        dev_df=dev_df,
        noise_df=noise_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        cfg=cfg,
        seeds=(42, 43, 44, 45, 46),
    )
    loro_ece = audit_loro_fragility_and_ece(oof5)

    payload = {
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "config_hash": cfg.config_hash(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "check_1_monotonicity": mono,
        "check_5_label_shuffle_sanity": shuffle_cmp,
        "check_6_and_7_loro_fragility_and_ece": loro_ece,
    }
    out_path = REPO_ROOT / "ml" / "results" / "d4_ml_addendum_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[audit] Saved {out_path} in {payload['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
