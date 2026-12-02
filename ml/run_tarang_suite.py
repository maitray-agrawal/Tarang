"""DEV-only runner for A4 Ghost Channel, A5 24-trial search, and A6 E1-E4 comparisons."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import itertools
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import PHYSICAL_MODALITIES  # noqa: E402

from ml.baselines import _predict_probs_for_fold, load_dev_inputs  # noqa: E402
from ml.diagnostics.core import (  # noqa: E402
    _safe_balanced_accuracy,
    majority_baseline_oof,
    paired_comparison_against_ref,
    stratified_random_baseline_oof,
    summarize_predictions,
    uniform_random_baseline_oof,
)
from ml.metrics import DEFAULT_LABELS, macro_f1  # noqa: E402
from ml.tarang_trainer import (  # noqa: E402
    TarangTrainConfig,
    _eval_tarang_cv,
    prepare_dev_cached_corruptions,
)

BASELINE_METHODS: tuple[str, ...] = (
    "B1_vibration",
    "B1_acoustic",
    "B1_power",
    "B2_early_fusion",
    "B3_late_fusion",
    "B4_mask_aware",
)


def build_search_grid(max_trials: int = 24) -> list[TarangTrainConfig]:
    """Generate deterministic bounded search grid (<= 24 trials)."""
    grid = [
        TarangTrainConfig(dropout_p=dp, emb_dim=ed, weight_decay=wd, lr=lr)
        for dp, ed, wd, lr in itertools.product(
            (0.20, 0.35),
            (32, 64),
            (1e-4, 1e-3, 1e-2),
            (3e-4, 1e-3),
        )
    ]
    return grid[:max_trials]


def run_bounded_search(
    *,
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    trials_csv: Path = REPO_ROOT / "artifacts" / "trials.csv",
    summary_json: Path = REPO_ROOT / "ml" / "results" / "search_summary.json",
    max_trials: int = 24,
) -> dict[str, Any]:
    """Run <=24 bounded DEV trials with config hashes; select by E1-E4 retention & BalAcc."""
    grid = build_search_grid(max_trials=max_trials)
    existing: dict[str, dict[str, Any]] = {}
    if trials_csv.exists():
        for row in pd.read_csv(trials_csv).to_dict(orient="records"):
            existing[str(row["config_hash"])] = row

    trials_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "trial_id",
        "config_hash",
        "dropout_p",
        "emb_dim",
        "weight_decay",
        "lr",
        "fold_mean_bal_acc_retention_e1_e4",
        "e2_e4_bal_acc_retention",
        "mean_e1_e4_bal_acc",
        "e1_bal_acc",
        "e2_bal_acc",
        "e3_bal_acc",
        "e4_bal_acc",
        "e1_macro_f1",
        "e2_macro_f1",
        "e3_macro_f1",
        "e4_macro_f1",
    ]

    records: list[dict[str, Any]] = []
    for idx, cfg in enumerate(grid):
        h = cfg.config_hash()
        if h in existing:
            records.append(existing[h])
            print(f"[search] cached trial {idx+1}/{len(grid)} hash={h}", flush=True)
            continue

        print(
            f"[search] running trial {idx+1}/{len(grid)} hash={h} "
            f"(dp={cfg.dropout_p}, emb={cfg.emb_dim}, wd={cfg.weight_decay}, lr={cfg.lr})",
            flush=True,
        )
        res = _eval_tarang_cv(
            dev_df=dev_df,
            noise_df=noise_df,
            folds=folds,
            groups=groups,
            power_linked=power_linked,
            cfg=cfg,
            seeds=(42,),
            n_boot=200,
            compute_ghost=False,
        )
        sc = res["scenarios"]
        rec = {
            "trial_id": idx + 1,
            "config_hash": h,
            "dropout_p": cfg.dropout_p,
            "emb_dim": cfg.emb_dim,
            "weight_decay": cfg.weight_decay,
            "lr": cfg.lr,
            "fold_mean_bal_acc_retention_e1_e4": res["mean_e1_e4_fold_retention_balanced_accuracy"],
            "e2_e4_bal_acc_retention": res["mean_e2_e4_retention_balanced_accuracy"],
            "mean_e1_e4_bal_acc": res["mean_e1_e4_balanced_accuracy"],
            "e1_bal_acc": sc["E1"]["pooled_oof_balanced_accuracy"],
            "e2_bal_acc": sc["E2"]["pooled_oof_balanced_accuracy"],
            "e3_bal_acc": sc["E3"]["pooled_oof_balanced_accuracy"],
            "e4_bal_acc": sc["E4"]["pooled_oof_balanced_accuracy"],
            "e1_macro_f1": sc["E1"]["pooled_oof_macro_f1"],
            "e2_macro_f1": sc["E2"]["pooled_oof_macro_f1"],
            "e3_macro_f1": sc["E3"]["pooled_oof_macro_f1"],
            "e4_macro_f1": sc["E4"]["pooled_oof_macro_f1"],
        }
        records.append(rec)
        with trials_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(records)

    ranked = sorted(
        records,
        key=lambda r: (
            float(r["fold_mean_bal_acc_retention_e1_e4"]),
            float(r["mean_e1_e4_bal_acc"]),
        ),
        reverse=True,
    )
    winner = ranked[0]
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "selection_criterion": (
            "DEV-fold mean balanced accuracy retention under E1-E4, tie-break mean_e1_e4_bal_acc"
        ),
        "n_trials": len(records),
        "trials_csv": "artifacts/trials.csv",
        "winning_trial": winner,
        "top_5": ranked[:5],
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarize_ghost_results(
    res: dict[str, Any],
    *,
    ghost_json: Path = REPO_ROOT / "ml" / "results" / "ghost_channel_dev.json",
) -> dict[str, Any]:
    """Summarize Ghost Channel reconstruction vs mean-embedding & run-shuffled baselines."""
    fold_rows = res["ghost_fold_rows"]
    run_rows = res["ghost_run_records"]
    by_mod: dict[str, Any] = {}
    any_fail = False
    for mod in PHYSICAL_MODALITIES:
        f_m = [r for r in fold_rows if r["modality"] == mod]
        r_m = [r for r in run_rows if r["modality"] == mod]
        g_mse = float(np.mean([r["ghost_mse"] for r in f_m])) if f_m else 0.0
        m_mse = float(np.mean([r["mean_baseline_mse"] for r in f_m])) if f_m else 0.0
        s_mse = float(np.mean([r["run_shuffled_mse"] for r in f_m])) if f_m else 0.0
        g_cos = float(np.mean([r["ghost_cosine"] for r in f_m])) if f_m else 0.0
        m_cos = float(np.mean([r["mean_baseline_cosine"] for r in f_m])) if f_m else 0.0
        s_cos = float(np.mean([r["run_shuffled_cosine"] for r in f_m])) if f_m else 0.0
        beats_mse = bool(g_mse < m_mse)
        beats_cos = bool(g_cos > m_cos)
        if not (beats_mse and beats_cos):
            any_fail = True
        by_mod[mod] = {
            "n_folds_with_healthy_windows": len(f_m),
            "ghost_mse_fold_mean": round(g_mse, 6),
            "ghost_mse_fold_std": round(
                float(np.std([r["ghost_mse"] for r in f_m], ddof=1)) if len(f_m) > 1 else 0.0, 6
            ),
            "mean_baseline_mse_fold_mean": round(m_mse, 6),
            "run_shuffled_mse_fold_mean": round(s_mse, 6),
            "ghost_cosine_fold_mean": round(g_cos, 6),
            "ghost_cosine_fold_std": round(
                float(np.std([r["ghost_cosine"] for r in f_m], ddof=1)) if len(f_m) > 1 else 0.0, 6
            ),
            "mean_baseline_cosine_fold_mean": round(m_cos, 6),
            "run_shuffled_cosine_fold_mean": round(s_cos, 6),
            "beats_mean_mse": beats_mse,
            "beats_mean_cosine": beats_cos,
            "fold_win_count_vs_mean_mse": sum(1 for r in f_m if r["beats_mean_mse"]),
            "run_win_count_vs_mean_mse": sum(1 for r in r_m if r["beats_mean_mse"]),
            "n_runs_evaluated": len(r_m),
        }

    out = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config_hash": res["config_hash"],
        "evaluation_scope": "DEV healthy ('normal') validation windows across group folds",
        "beats_mean_baseline_all_modalities": not any_fail,
        "flag_note": (
            "All modalities beat mean-embedding baseline on MSE and cosine."
            if not any_fail
            else (
                "HONEST NEGATIVE FLAG: one or more modalities did not beat the "
                "healthy mean-embedding baseline."
            )
        ),
        "by_modality": by_mod,
        "by_fold": fold_rows,
        "by_run": run_rows,
    }
    ghost_json.parent.mkdir(parents=True, exist_ok=True)
    ghost_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _apply_baseline_scenario_df(
    df_va: pd.DataFrame,
    noise_df: pd.DataFrame,
    groups: dict[str, list[str]],
    power_linked: list[str],
    scenario: str,
) -> tuple[pd.DataFrame, str | None]:
    """Build baseline df_va for E1/E2/E3/E4 consistent with B1-B4 evaluation."""
    out = df_va.copy()
    if scenario == "E1":
        return out, None
    if scenario == "E2":
        for c in groups["vibration"]:
            if c in out.columns:
                out[c] = 0.0
        return out, "vibration"
    if scenario == "E3":
        merged = out[["window_id"]].merge(noise_df, on="window_id", how="left")
        for c in groups["acoustic"]:
            out[c] = merged[f"noise__{c}"].to_numpy(dtype=np.float64)
        return out, None
    if scenario == "E4":
        for c in [*groups["power"], *power_linked]:
            if c in out.columns:
                out[c] = 0.0
        return out, "power"
    raise ValueError(f"Unknown scenario: {scenario!r}")


def _eval_baseline_scenario(
    method: str,
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    scenario: str,
    *,
    family: str = "hgb",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate B1..B4 across 5 DEV group folds & 5 seeds under E1/E2/E3/E4."""
    active_folds = [f for f in folds if not dev_df[dev_df["run_id"].isin(f["val_runs"])].empty]
    seed_probs_list: list[np.ndarray] = []
    seed_bal_accs: list[float] = []
    seed_f1s: list[float] = []
    oof_y: list[str] = []
    oof_rids: list[str] = []
    fold_meta: list[tuple[int, list[str], int, int]] = []

    for s_idx, seed in enumerate(seeds):
        fold_probs: list[np.ndarray] = []
        cursor = 0
        for fold in active_folds:
            df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
            df_va_clean = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
            df_va, forced_drop = _apply_baseline_scenario_df(
                df_va_clean, noise_df, groups, power_linked, scenario
            )
            probs = _predict_probs_for_fold(
                method,
                family,
                df_tr,
                df_va,
                groups,
                power_linked,
                seed=seed,
                forced_drop_modality=forced_drop if method == "B4_mask_aware" else None,
            )
            fold_probs.append(probs)
            if s_idx == 0:
                y_va = df_va_clean["label"].tolist()
                oof_y.extend(y_va)
                oof_rids.extend(df_va_clean["run_id"].astype(str).tolist())
                fold_meta.append(
                    (int(fold["fold"]), list(fold["val_runs"]), cursor, cursor + len(y_va))
                )
                cursor += len(y_va)
        p_mat = np.vstack(fold_probs)
        seed_probs_list.append(p_mat)
        preds_s = [DEFAULT_LABELS[int(i)] for i in np.argmax(p_mat, axis=1)]
        seed_bal_accs.append(_safe_balanced_accuracy(oof_y, preds_s))
        seed_f1s.append(macro_f1(oof_y, preds_s, labels=DEFAULT_LABELS))

    ens_probs = np.mean(seed_probs_list, axis=0)
    ens_preds = [DEFAULT_LABELS[int(i)] for i in np.argmax(ens_probs, axis=1)]
    fold_rows = []
    for fid, v_runs, i0, i1 in fold_meta:
        yf = oof_y[i0:i1]
        pf = ens_preds[i0:i1]
        fold_rows.append(
            {
                "fold": fid,
                "val_runs": v_runs,
                "n_val": i1 - i0,
                "classes_present": sorted(set(yf)),
                "present_classes_macro_f1": round(macro_f1(yf, pf, labels=None), 6),
                "fixed_classes_macro_f1": round(macro_f1(yf, pf, labels=DEFAULT_LABELS), 6),
                "balanced_accuracy": round(_safe_balanced_accuracy(yf, pf), 6),
            }
        )
    summary = summarize_predictions(
        f"{method}_{scenario}",
        oof_y,
        ens_preds,
        ens_probs,
        fold_rows,
        oof_rids,
        labels=DEFAULT_LABELS,
        seed=seeds[0],
        n_boot=n_boot,
    )
    summary["seed_summary"] = {
        "seeds": list(seeds),
        "balanced_accuracy_mean": round(float(np.mean(seed_bal_accs)), 6),
        "balanced_accuracy_std": round(
            float(np.std(seed_bal_accs, ddof=1)) if len(seeds) > 1 else 0.0, 6
        ),
        "macro_f1_mean": round(float(np.mean(seed_f1s)), 6),
        "macro_f1_std": round(
            float(np.std(seed_f1s, ddof=1)) if len(seeds) > 1 else 0.0, 6
        ),
    }
    return summary


def run_e1_e4_comparison(
    *,
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    winning_cfg: TarangTrainConfig,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_boot: int = 1000,
    output_json: Path = REPO_ROOT / "ml" / "results" / "tarang_e1_e4_dev.json",
    ghost_json: Path = REPO_ROOT / "ml" / "results" / "ghost_channel_dev.json",
) -> dict[str, Any]:
    """Evaluate 5-seed TARANG (w/ Ghost) and B1-B4 across E1..E4 with paired diffs & nulls."""
    print(f"[e1-e4] Evaluating 5-seed TARANG config={winning_cfg.config_hash()}", flush=True)
    tarang_res = _eval_tarang_cv(
        dev_df=dev_df,
        noise_df=noise_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        cfg=winning_cfg,
        seeds=seeds,
        n_boot=n_boot,
        compute_ghost=True,
    )
    ghost_summary = summarize_ghost_results(tarang_res, ghost_json=ghost_json)

    chance = {
        "majority_class": majority_baseline_oof(dev_df, folds),
        "stratified_random": stratified_random_baseline_oof(dev_df, folds, n_draws=1000, seed=42),
        "uniform_random": uniform_random_baseline_oof(dev_df, folds, n_draws=1000, seed=59),
        "theoretical_chance": {
            "balanced_accuracy": round(1.0 / len(DEFAULT_LABELS), 6),
            "uniform_macro_f1": round(1.0 / len(DEFAULT_LABELS), 6),
            "ovr_auroc": 0.5,
        },
    }

    scenarios = ("E1", "E2", "E3", "E4")
    by_scenario: dict[str, dict[str, Any]] = {sc: {} for sc in scenarios}
    for m in BASELINE_METHODS:
        print(f"[e1-e4] Evaluating baseline {m} under E1..E4", flush=True)
        e1_ba = 1e-6
        e1_f1 = 1e-6
        for sc in scenarios:
            res_m = _eval_baseline_scenario(
                m,
                dev_df,
                noise_df,
                folds,
                groups,
                power_linked,
                sc,
                family="hgb",
                seeds=seeds,
                n_boot=n_boot,
            )
            if sc == "E1":
                e1_ba = max(1e-6, float(res_m["pooled_oof_balanced_accuracy"]))
                e1_f1 = max(1e-6, float(res_m["pooled_oof_macro_f1"]))
                res_m["retention_balanced_accuracy"] = 1.0
                res_m["retention_macro_f1"] = 1.0
            else:
                res_m["retention_balanced_accuracy"] = round(
                    float(res_m["pooled_oof_balanced_accuracy"]) / e1_ba, 6
                )
                res_m["retention_macro_f1"] = round(
                    float(res_m["pooled_oof_macro_f1"]) / e1_f1, 6
                )
            by_scenario[sc][m] = res_m

    for sc in scenarios:
        by_scenario[sc]["TARANG"] = tarang_res["scenarios"][sc]

    # Attach paired differences vs B4_mask_aware and vs stratified random null per scenario
    strat_null = chance["stratified_random"]
    for sc in scenarios:
        b4 = by_scenario[sc]["B4_mask_aware"]
        b4_fold_map = {str(r["fold"]): r for r in b4["per_fold"]}
        b4_run_map = {str(r["run_id"]): r for r in b4["per_run"]}
        for _m, entry in by_scenario[sc].items():
            entry["paired_vs_B4"] = paired_comparison_against_ref(
                entry, b4_fold_map, b4_run_map, ref_name="B4_mask_aware"
            )
            entry["paired_vs_stratified_null"] = paired_comparison_against_ref(
                entry,
                strat_null["per_fold_expected"],
                strat_null["per_run_expected"],
                ref_name="stratified_random_null",
            )

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "seeds": list(seeds),
        "winning_config": tarang_res["config"],
        "winning_config_hash": tarang_res["config_hash"],
        "random_nulls": chance,
        "scenarios": by_scenario,
        "ghost_beats_mean_all": ghost_summary["beats_mean_baseline_all_modalities"],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TARANG search, Ghost Channel, and E1-E4 eval")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "data" / "raw" / "msm")
    parser.add_argument("--trials-csv", type=Path, default=REPO_ROOT / "artifacts" / "trials.csv")
    parser.add_argument("--max-trials", type=int, default=24)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--e1-e4-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args(argv)

    dev_df, splits, fg = load_dev_inputs(args.data_dir)
    folds = splits["group_k_folds"]
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]

    print("[cache] Preparing / loading DEV raw fault cache...", flush=True)
    noise_df = prepare_dev_cached_corruptions(raw_root=args.raw_root, data_dir=args.data_dir)

    win_cfg = TarangTrainConfig()
    if not args.e1_e4_only:
        search_res = run_bounded_search(
            dev_df=dev_df,
            noise_df=noise_df,
            folds=folds,
            groups=groups,
            power_linked=power_linked,
            trials_csv=args.trials_csv,
            max_trials=args.max_trials,
        )
        w = search_res["winning_trial"]
        win_cfg = TarangTrainConfig(
            dropout_p=float(w["dropout_p"]),
            emb_dim=int(w["emb_dim"]),
            weight_decay=float(w["weight_decay"]),
            lr=float(w["lr"]),
        )
        print("[search] Winner:", json.dumps(w), flush=True)
        if args.search_only:
            return 0
    elif (REPO_ROOT / "ml" / "results" / "search_summary.json").exists():
        w = json.loads(
            (REPO_ROOT / "ml" / "results" / "search_summary.json").read_text(encoding="utf-8")
        )["winning_trial"]
        win_cfg = TarangTrainConfig(
            dropout_p=float(w["dropout_p"]),
            emb_dim=int(w["emb_dim"]),
            weight_decay=float(w["weight_decay"]),
            lr=float(w["lr"]),
        )

    res = run_e1_e4_comparison(
        dev_df=dev_df,
        noise_df=noise_df,
        folds=folds,
        groups=groups,
        power_linked=power_linked,
        winning_cfg=win_cfg,
        seeds=tuple(args.seeds),
    )
    print(
        json.dumps(
            {
                sc: {
                    m: {
                        "bal_acc": ent["pooled_oof_balanced_accuracy"],
                        "macro_f1": ent["pooled_oof_macro_f1"],
                        "retention_ba": ent.get("retention_balanced_accuracy"),
                    }
                    for m, ent in entries.items()
                }
                for sc, entries in res["scenarios"].items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
