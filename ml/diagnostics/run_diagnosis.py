"""DEV-only statistical & ML learnability diagnosis CLI producing .brain/DIAGNOSIS.md."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ingestion.loaders import validate_and_describe_run  # noqa: E402
from app.preprocessing.features import extract_run_window_features  # noqa: E402
from app.preprocessing.windowing import generate_run_windows  # noqa: E402

from ml.baselines import _build_estimator, load_dev_inputs  # noqa: E402
from ml.diagnostics.core import (  # noqa: E402
    BINARY_LABELS,
    binarize_labels,
    classify_evidence_tier,
    compute_eta_squared,
    cramers_v,
    evaluate_b3_late_fusion,
    evaluate_observed_and_permutation_null,
    majority_baseline_oof,
    paired_comparison_against_ref,
    robust_scale_by_run,
    stratified_random_baseline_oof,
    uniform_random_baseline_oof,
)
from ml.diagnostics.markdown import write_diagnosis_markdown  # noqa: E402
from ml.metrics import DEFAULT_LABELS, macro_f1  # noqa: E402


def _section1_run_table_and_confounding(
    dev_df: pd.DataFrame,
    splits: dict[str, Any],
    raw_root: Path,
) -> dict[str, Any]:
    """Build per-DEV-run table and measure class confounding with run/tool/cutting regime."""
    dev_runs = sorted(splits["fold_population_run_ids"])
    split_lookup = {
        e["run_id"]: sp
        for sp in ("train", "val")
        for e in splits["splits"][sp]
    }
    rows: list[dict[str, Any]] = []
    win_meta_records: list[dict[str, Any]] = []

    for rid in dev_runs:
        sub = dev_df[dev_df["run_id"] == rid]
        lbl_df = pd.read_csv(raw_root / "imi_vm20i" / rid / "label.csv")
        cls_counts = {
            c: int((sub["label"] == c).sum()) if not sub.empty else 0
            for c in DEFAULT_LABELS
        }
        active_classes = [c for c, cnt in cls_counts.items() if cnt > 0]
        tools = sorted(lbl_df["Tool"].dropna().astype(str).unique().tolist())
        wps = sorted(lbl_df["Workpiece"].dropna().astype(str).unique().tolist())
        n_vals = sorted(lbl_df["N"].dropna().astype(int).unique().tolist())
        f_vals = sorted([round(float(x), 3) for x in lbl_df["F"].dropna().unique().tolist()])
        ap_vals = sorted([round(float(x), 3) for x in lbl_df["ap"].dropna().unique().tolist()])
        ae_vals = sorted([round(float(x), 4) for x in lbl_df["ae"].dropna().unique().tolist()])

        rows.append(
            {
                "run_id": rid,
                "split": split_lookup[rid],
                "total_windows": len(sub),
                "normal": cls_counts["normal"],
                "abnormal": cls_counts["abnormal"],
                "defective_tool": cls_counts["defective_tool"],
                "n_classes_present": len(active_classes),
                "is_single_class": len(active_classes) == 1,
                "tools": tools,
                "workpieces": wps,
                "spindle_N_values": n_vals,
                "feed_F_values": f_vals,
                "ap_mm_values": ap_vals,
                "ae_mm_values": ae_vals,
                "ctx_spindle_rpm_mean": (
                    round(float(sub["ctx_spindle_rpm_mean"].mean()), 1)
                    if not sub.empty
                    else None
                ),
                "ctx_feed_mm_s_mean": (
                    round(float(sub["ctx_feed_mm_s_mean"].mean()), 2)
                    if not sub.empty
                    else None
                ),
                "pwr_watt_mean": (
                    round(float(sub["pwr_watt_mean"].mean()), 1) if not sub.empty else None
                ),
            }
        )
        for lbl_val in sub["label"].tolist():
            win_meta_records.append(
                {
                    "run_id": rid,
                    "label": lbl_val,
                    "tool": "|".join(tools),
                    "workpiece": "|".join(wps),
                    "ap_ae": f"{ap_vals}:{ae_vals}",
                }
            )

    wdf = pd.DataFrame(win_meta_records)
    confounding = {
        "cramers_v_run_id_vs_class": round(cramers_v(wdf["run_id"], wdf["label"]), 4),
        "cramers_v_tool_vs_class": round(cramers_v(wdf["tool"], wdf["label"]), 4),
        "cramers_v_workpiece_vs_class": round(cramers_v(wdf["workpiece"], wdf["label"]), 4),
        "cramers_v_ap_ae_vs_class": round(cramers_v(wdf["ap_ae"], wdf["label"]), 4),
        "single_class_run_count": sum(1 for r in rows if r["is_single_class"]),
        "multi_class_run_count": sum(1 for r in rows if r["n_classes_present"] >= 2),
        "empty_run_count": sum(1 for r in rows if r["total_windows"] == 0),
    }

    # Cutting-condition-only cross-run Macro-F1 (spindle RPM + feed mm/s)
    cut_cols = [
        "ctx_spindle_rpm_mean",
        "ctx_spindle_rpm_max",
        "ctx_spindle_rpm_std",
        "ctx_feed_mm_s_mean",
        "ctx_feed_mm_s_max",
        "ctx_feed_mm_s_std",
    ]
    oof_y: list[str] = []
    oof_p: list[str] = []
    for fold in splits["group_k_folds"]:
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])]
        df_va = dev_df[dev_df["run_id"].isin(fold["val_runs"])]
        if df_va.empty:
            continue
        sc = StandardScaler()
        clf = _build_estimator("hgb", seed=42)
        clf.fit(sc.fit_transform(df_tr[cut_cols]), df_tr["label"])
        oof_y.extend(df_va["label"].tolist())
        oof_p.extend([str(x) for x in clf.predict(sc.transform(df_va[cut_cols]))])

    confounding["cutting_conditions_only_cross_run_macro_f1"] = round(
        macro_f1(oof_y, oof_p, labels=DEFAULT_LABELS), 4
    )
    return {"run_table": rows, "confounding": confounding}


def _section4_domain_shift(
    dev_df: pd.DataFrame, fg: dict[str, Any]
) -> dict[str, Any]:
    """Predict run_id with window-level stratified CV and compute ANOVA eta^2."""
    groups = fg["groups"]
    all_cols = [*groups["vibration"], *groups["acoustic"], *groups["power"], *groups["context"]]
    feature_sets = {
        "all_features": all_cols,
        "vibration": groups["vibration"],
        "acoustic": groups["acoustic"],
        "power": groups["power"],
        "context": groups["context"],
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_run = dev_df["run_id"].to_numpy(dtype=object)
    run_labels = sorted(set(y_run.tolist()))

    run_pred_results: dict[str, Any] = {}
    for name, cols in feature_sets.items():
        X = dev_df[cols].to_numpy(dtype=np.float64)
        oof_t: list[str] = []
        oof_p: list[str] = []
        for tr_idx, va_idx in skf.split(X, y_run):
            sc = StandardScaler()
            clf = _build_estimator("hgb", seed=42)
            clf.fit(sc.fit_transform(X[tr_idx]), y_run[tr_idx])
            oof_t.extend(y_run[va_idx].tolist())
            oof_p.extend([str(x) for x in clf.predict(sc.transform(X[va_idx]))])
        run_pred_results[name] = {
            "n_features": len(cols),
            "accuracy": round(float(accuracy_score(oof_t, oof_p)), 4),
            "macro_f1": round(macro_f1(oof_t, oof_p, labels=run_labels), 4),
            "chance_accuracy": round(1.0 / len(run_labels), 4),
        }

    # Eta^2 variance decomposition by run_id vs by class
    y_cls = dev_df["label"].to_numpy(dtype=object)
    eta_rows: list[dict[str, Any]] = []
    for grp_name in ("vibration", "acoustic", "power", "context"):
        for col in groups[grp_name]:
            vals = dev_df[col].to_numpy(dtype=np.float64)
            e_run = compute_eta_squared(vals, y_run)
            e_cls = compute_eta_squared(vals, y_cls)
            eta_rows.append(
                {
                    "feature": col,
                    "group": grp_name,
                    "eta2_run": round(e_run, 4),
                    "eta2_class": round(e_cls, 4),
                    "ratio_run_over_class": round(e_run / max(1e-4, e_cls), 2),
                }
            )
    edf = pd.DataFrame(eta_rows)
    by_mod = {
        grp_name: {
            "mean_eta2_run": round(float(sub["eta2_run"].mean()), 4),
            "mean_eta2_class": round(float(sub["eta2_class"].mean()), 4),
            "max_eta2_run": round(float(sub["eta2_run"].max()), 4),
            "max_eta2_class": round(float(sub["eta2_class"].max()), 4),
        }
        for grp_name, sub in edf.groupby("group")
    }
    return {
        "run_id_prediction_window_cv": run_pred_results,
        "eta_squared_by_modality": by_mod,
        "top_15_by_eta2_run": (
            edf.sort_values("eta2_run", ascending=False).head(15).to_dict(orient="records")
        ),
        "top_15_by_eta2_class": (
            edf.sort_values("eta2_class", ascending=False).head(15).to_dict(orient="records")
        ),
    }


def _section5_within_run_upper_bound(
    dev_df: pd.DataFrame, fg: dict[str, Any]
) -> dict[str, Any]:
    """NOT REPORTABLE diagnostic: stratified window CV within multi-class DEV runs."""
    groups = fg["groups"]
    all_cols = [*groups["vibration"], *groups["acoustic"], *groups["power"], *groups["context"]]
    col_sets = {
        "B1_vibration": groups["vibration"],
        "B1_acoustic": groups["acoustic"],
        "B1_power": groups["power"],
        "B2_early_fusion": all_cols,
    }
    per_run: list[dict[str, Any]] = []
    for rid, sub in dev_df.groupby("run_id", sort=True):
        sub = sub.reset_index(drop=True)
        counts = Counter(sub["label"].tolist())
        if len(counts) < 2:
            continue
        min_cnt = min(counts.values())
        n_splits = min(5, min_cnt)
        if n_splits < 2:
            continue
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        y = sub["label"].to_numpy(dtype=object)
        cls_present = sorted(counts.keys())
        scores: dict[str, float] = {}
        for name, cols in col_sets.items():
            X = sub[cols].to_numpy(dtype=np.float64)
            oof_t, oof_p = [], []
            for tr_i, va_i in skf.split(X, y):
                sc = StandardScaler()
                clf = _build_estimator("hgb", seed=42)
                clf.fit(sc.fit_transform(X[tr_i]), y[tr_i])
                oof_t.extend(y[va_i].tolist())
                oof_p.extend([str(v) for v in clf.predict(sc.transform(X[va_i]))])
            scores[name] = round(macro_f1(oof_t, oof_p, labels=cls_present), 4)
        per_run.append(
            {
                "run_id": str(rid),
                "n_windows": len(sub),
                "classes": dict(sorted(counts.items())),
                "cv_folds": n_splits,
                "within_run_macro_f1": scores,
            }
        )

    # Pooled stratified CV across the multi-class runs ONLY (still leaky upper bound!)
    multi_rids = [r["run_id"] for r in per_run]
    multi_df = dev_df[dev_df["run_id"].isin(multi_rids)].reset_index(drop=True)
    y_m = multi_df["label"].to_numpy(dtype=object)
    skf_m = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pooled_scores: dict[str, float] = {}
    for name, cols in col_sets.items():
        X_m = multi_df[cols].to_numpy(dtype=np.float64)
        oof_t, oof_p = [], []
        for tr_i, va_i in skf_m.split(X_m, y_m):
            sc = StandardScaler()
            clf = _build_estimator("hgb", seed=42)
            clf.fit(sc.fit_transform(X_m[tr_i]), y_m[tr_i])
            oof_t.extend(y_m[va_i].tolist())
            oof_p.extend([str(v) for v in clf.predict(sc.transform(X_m[va_i]))])
        pooled_scores[name] = round(macro_f1(oof_t, oof_p, labels=DEFAULT_LABELS), 4)

    return {
        "warning": "NOT REPORTABLE — stratified window CV has within-run temporal/run leakage",
        "per_multiclass_run": per_run,
        "pooled_multiclass_runs_window_cv": pooled_scores,
    }


def _build_dev_2s_dataset(
    raw_root: Path,
    splits: dict[str, Any],
    cache_path: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Extract window_s=2.0, hop_s=1.0 features strictly on DEV runs only."""
    dev_runs = sorted(splits["fold_population_run_ids"])
    split_lookup = {
        e["run_id"]: sp for sp in ("train", "val") for e in splits["splits"][sp]
    }
    if cache_path.exists():
        df2 = pd.read_parquet(cache_path)
    else:
        frames: list[pd.DataFrame] = []
        for rid in dev_runs:
            rdir = raw_root / "imi_vm20i" / rid
            manifest = validate_and_describe_run(rdir, machine_config="imi_vm20i")
            wins = generate_run_windows(
                manifest, window_s=2.0, hop_s=1.0, min_label_overlap=0.80
            )
            if not wins:
                continue
            df_r = extract_run_window_features(manifest, wins)
            if not df_r.empty:
                df_r["split"] = split_lookup[rid]
                frames.append(df_r)
        df2 = pd.concat(frames, ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df2.to_parquet(cache_path, index=False)

    surviving_runs = set(df2["run_id"].astype(str).unique())
    folds2: list[dict[str, Any]] = []
    for f in splits["group_k_folds"]:
        tr_r = [r for r in f["train_runs"] if r in surviving_runs]
        va_r = [r for r in f["val_runs"] if r in surviving_runs]
        if tr_r and va_r:
            folds2.append({"fold": int(f["fold"]), "train_runs": tr_r, "val_runs": va_r})
    return df2, folds2


def _attach_paired_comparisons(
    entries: dict[str, Any],
    strat_null: dict[str, Any],
    b4_entry: dict[str, Any] | None = None,
) -> None:
    """Attach paired fold & run comparisons against stratified-random null and B4."""
    b4_fold_map = (
        {str(r["fold"]): r for r in b4_entry["per_fold"]} if b4_entry is not None else {}
    )
    b4_run_map = (
        {str(r["run_id"]): r for r in b4_entry["per_run"]} if b4_entry is not None else {}
    )
    for _m, entry in entries.items():
        paired: dict[str, Any] = {
            "vs_stratified_null": paired_comparison_against_ref(
                entry,
                strat_null["per_fold_expected"],
                strat_null["per_run_expected"],
                ref_name="stratified_random_null",
            )
        }
        if b4_entry is not None:
            paired["vs_B4_mask_aware"] = paired_comparison_against_ref(
                entry, b4_fold_map, b4_run_map, ref_name="B4_mask_aware"
            )
        entry["paired_comparisons"] = paired


def run_full_diagnosis(
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    data_dir: Path = REPO_ROOT / "data" / "processed",
    output_json: Path = REPO_ROOT / "artifacts" / "diagnostics" / "dev_diagnosis.json",
    report_md: Path = REPO_ROOT / ".brain" / "DIAGNOSIS.md",
    n_permutations: int = 200,
    n_null_draws: int = 1000,
    max_workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 7 diagnostic checks on DEV runs only and write JSON + .brain/DIAGNOSIS.md."""
    dev_df, splits, fg = load_dev_inputs(data_dir)
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    folds = splits["group_k_folds"]
    all_model_cols = fg["model_feature_columns"]

    sec1 = _section1_run_table_and_confounding(dev_df, splits, raw_root)
    print("[diagnosis] section 1 complete", flush=True)

    # Section 2 & 3: Chance baselines (1000 draws) + observed baselines w/ 200-perm null
    chance = {
        "majority_class": majority_baseline_oof(dev_df, folds),
        "stratified_random": stratified_random_baseline_oof(
            dev_df, folds, n_draws=n_null_draws, seed=seed
        ),
        "uniform_random": uniform_random_baseline_oof(
            dev_df, folds, n_draws=n_null_draws, seed=seed + 17
        ),
        "theoretical_chance": {
            "balanced_accuracy": round(1.0 / len(DEFAULT_LABELS), 6),
            "ovr_auroc": 0.5,
            "uniform_macro_f1": round(1.0 / len(DEFAULT_LABELS), 6),
        },
    }
    baseline_methods = (
        "B1_vibration",
        "B1_acoustic",
        "B1_power",
        "B2_early_fusion",
        "B4_mask_aware",
    )
    baselines_diag: dict[str, Any] = {}
    for m in baseline_methods:
        print(f"[diagnosis] running baseline + {n_permutations}-perm null: {m}", flush=True)
        baselines_diag[m] = evaluate_observed_and_permutation_null(
            m,
            dev_df,
            folds,
            groups,
            power_linked,
            labels=DEFAULT_LABELS,
            n_permutations=n_permutations,
            seed=seed,
            max_workers=max_workers,
        )
    baselines_diag["B3_late_fusion"] = evaluate_b3_late_fusion(
        dev_df, folds, groups, labels=DEFAULT_LABELS, seed=seed
    )
    _attach_paired_comparisons(
        baselines_diag, chance["stratified_random"], baselines_diag["B4_mask_aware"]
    )
    print("[diagnosis] sections 2 & 3 complete", flush=True)

    sec4 = _section4_domain_shift(dev_df, fg)
    sec5 = _section5_within_run_upper_bound(dev_df, fg)
    print("[diagnosis] sections 4 & 5 complete", flush=True)

    # Section 6: Four Candidate Fixes (each evaluated w/ 200-perm null + paired checks)
    print("[diagnosis] running candidate fix (a) per-run robust norm", flush=True)
    cand_a_df = robust_scale_by_run(dev_df, all_model_cols)
    cand_a = {
        m: evaluate_observed_and_permutation_null(
            m,
            cand_a_df,
            folds,
            groups,
            power_linked,
            n_permutations=n_permutations,
            seed=seed,
            max_workers=max_workers,
        )
        for m in ("B1_vibration", "B1_acoustic", "B1_power", "B2_early_fusion")
    }
    _attach_paired_comparisons(
        cand_a, chance["stratified_random"], baselines_diag["B4_mask_aware"]
    )

    print("[diagnosis] running candidate fix (b) cutting-condition residual", flush=True)
    cand_b = {
        m: evaluate_observed_and_permutation_null(
            m,
            dev_df,
            folds,
            groups,
            power_linked,
            n_permutations=n_permutations,
            seed=seed,
            residualize_ctx=True,
            max_workers=max_workers,
        )
        for m in ("B1_vibration", "B1_acoustic", "B1_power", "B2_early_fusion")
    }
    _attach_paired_comparisons(
        cand_b, chance["stratified_random"], baselines_diag["B4_mask_aware"]
    )

    print("[diagnosis] running candidate fix (c) binary target", flush=True)
    cand_c_df = binarize_labels(dev_df)
    binary_prevalence = {
        lbl: {
            "count": int((cand_c_df["label"] == lbl).sum()),
            "fraction": round(float((cand_c_df["label"] == lbl).mean()), 6),
        }
        for lbl in BINARY_LABELS
    }
    binary_chance = {
        "prevalence": binary_prevalence,
        "majority_class": majority_baseline_oof(cand_c_df, folds, labels=BINARY_LABELS),
        "stratified_random": stratified_random_baseline_oof(
            cand_c_df, folds, labels=BINARY_LABELS, n_draws=n_null_draws, seed=seed
        ),
        "uniform_random": uniform_random_baseline_oof(
            cand_c_df, folds, labels=BINARY_LABELS, n_draws=n_null_draws, seed=seed + 17
        ),
        "theoretical_chance": {
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "not_normal_prevalence": binary_prevalence["not_normal"]["fraction"],
            "normal_prevalence": binary_prevalence["normal"]["fraction"],
        },
    }
    cand_c = {
        m: evaluate_observed_and_permutation_null(
            m,
            cand_c_df,
            folds,
            groups,
            power_linked,
            labels=BINARY_LABELS,
            n_permutations=n_permutations,
            seed=seed,
            max_workers=max_workers,
        )
        for m in ("B1_vibration", "B1_acoustic", "B1_power", "B2_early_fusion")
    }
    _attach_paired_comparisons(cand_c, binary_chance["stratified_random"], b4_entry=None)

    print("[diagnosis] extracting & running candidate fix (d) 2.0s windows", flush=True)
    df2, folds2 = _build_dev_2s_dataset(
        raw_root, splits, output_json.parent / "dev_features_w2s.parquet"
    )
    cand_d_strat = stratified_random_baseline_oof(
        df2, folds2, n_draws=n_null_draws, seed=seed
    )
    cand_d_unif = uniform_random_baseline_oof(
        df2, folds2, n_draws=n_null_draws, seed=seed + 17
    )
    cand_d_maj = majority_baseline_oof(df2, folds2)
    cand_d = {
        m: evaluate_observed_and_permutation_null(
            m,
            df2,
            folds2,
            groups,
            power_linked,
            n_permutations=n_permutations,
            seed=seed,
            max_workers=max_workers,
        )
        for m in ("B1_vibration", "B1_acoustic", "B1_power", "B2_early_fusion")
    }
    _attach_paired_comparisons(cand_d, cand_d_strat, b4_entry=None)
    cand_d_meta = {
        "n_windows": len(df2),
        "run_counts": {str(k): int(v) for k, v in df2["run_id"].value_counts().items()},
        "class_counts": {str(k): int(v) for k, v in df2["label"].value_counts().items()},
        "n_folds": len(folds2),
        "chance": {
            "majority_class": cand_d_maj,
            "stratified_random": cand_d_strat,
            "uniform_random": cand_d_unif,
            "theoretical_chance": {
                "balanced_accuracy": round(1.0 / len(DEFAULT_LABELS), 6),
                "ovr_auroc": 0.5,
                "uniform_macro_f1": round(1.0 / len(DEFAULT_LABELS), 6),
            },
        },
    }

    # Section 7: Honest 3-Tier Evidence Classification (vs stratified & uniform random nulls)
    tiers_by_suite: dict[str, dict[str, Any]] = {
        "baselines_3class": {
            m: classify_evidence_tier(
                r, chance["stratified_random"], chance["uniform_random"]
            )
            for m, r in baselines_diag.items()
        },
        "b_cutting_condition_residual_3class": {
            m: classify_evidence_tier(
                r, chance["stratified_random"], chance["uniform_random"]
            )
            for m, r in cand_b.items()
        },
        "c_binary_gate": {
            m: classify_evidence_tier(
                r, binary_chance["stratified_random"], binary_chance["uniform_random"]
            )
            for m, r in cand_c.items()
        },
    }

    tier_lists: dict[str, list[str]] = {
        "tier_1_ci_excludes_nulls": [],
        "tier_2_point_only": [],
        "tier_3_does_not_beat_nulls": [],
    }
    for suite_name, entries in tiers_by_suite.items():
        for m, td in entries.items():
            # Classify conservatively: only Tier (i) if BOTH Macro-F1 and Balanced Accuracy CIs
            # exclude nulls (track separately too in the JSON/table)
            label_tag = f"{suite_name}::{m}"
            f1_t = td["macro_f1_tier"]
            ba_t = td["balanced_accuracy_tier"]
            if f1_t == "tier_1_ci_excludes_nulls" and ba_t == "tier_1_ci_excludes_nulls":
                tier_lists["tier_1_ci_excludes_nulls"].append(label_tag)
            elif f1_t in {"tier_1_ci_excludes_nulls", "tier_2_point_only"} or ba_t in {
                "tier_1_ci_excludes_nulls",
                "tier_2_point_only",
            }:
                tier_lists["tier_2_point_only"].append(label_tag)
            else:
                tier_lists["tier_3_does_not_beat_nulls"].append(label_tag)

    tier_1_f1 = [
        f"{s}::{m}"
        for s, ent in tiers_by_suite.items()
        for m, td in ent.items()
        if td["macro_f1_tier"] == "tier_1_ci_excludes_nulls"
    ]
    tier_1_ba = [
        f"{s}::{m}"
        for s, ent in tiers_by_suite.items()
        for m, td in ent.items()
        if td["balanced_accuracy_tier"] == "tier_1_ci_excludes_nulls"
    ]

    if tier_lists["tier_1_ci_excludes_nulls"]:
        verdict = "TIER_1_CONFIRMED_SIGNAL"
    elif tier_lists["tier_2_point_only"]:
        verdict = (
            "WEAK POINT-ESTIMATE SIGNAL ONLY (NO METHOD REACHES TIER (i) ON BOTH "
            "MACRO-F1 AND BALANCED ACCURACY; RANDOM NULLS FALL INSIDE 95% BOOTSTRAP CIs)"
        )
    else:
        verdict = "NO_CROSS_RUN_SIGNAL_ABOVE_RANDOM_NULLS"

    unfixed_sig = [
        m
        for m in baseline_methods
        if baselines_diag[m]["permutation_null"]["beats_null_p05"]
    ]
    fix_hits = {
        "a_per_run_robust_norm": [
            m for m, r in cand_a.items() if r["permutation_null"]["beats_null_p05"]
        ],
        "b_cutting_condition_residual": [
            m for m, r in cand_b.items() if r["permutation_null"]["beats_null_p05"]
        ],
        "c_binary_target": [
            m for m, r in cand_c.items() if r["permutation_null"]["beats_null_p05"]
        ],
        "d_longer_windows_2s": [
            m for m, r in cand_d.items() if r["permutation_null"]["beats_null_p05"]
        ],
    }
    headline_metric_set = {
        "primary": [
            "Balanced Accuracy (pooled OOF + 1000-rep run-cluster bootstrap 95% CI)",
            "Pooled 3-Class OOF Macro-F1 (+ 1000-rep run-cluster bootstrap 95% CI)",
            "Per-Class Recall (normal, abnormal, defective_tool + 95% bootstrap CIs)",
        ],
        "secondary": [
            "One-vs-Rest AUROC (macro + per-class, chance = 0.5000)",
            "Binary normal-vs-not_normal Balanced Accuracy & OvR AUROC vs "
            "0.5000 chance & prevalence",
            "Paired fold & run deltas vs Stratified Random Null (1000 draws) and vs "
            "B4_mask_aware",
        ],
        "required_table_null_lines": [
            "Majority-class baseline",
            "Stratified-random null (1000 draws)",
            "Uniform-random 1/K null (1000 draws)",
            "Theoretical chance (0.5000 for binary Balanced Accuracy & OvR AUROC)",
        ],
    }

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs_never_read": ["dataset4", "dataset5"],
        "n_permutations": n_permutations,
        "n_null_draws": n_null_draws,
        "section_1_run_table_confounding": sec1,
        "section_2_3_chance_and_baselines": {"chance": chance, "baselines": baselines_diag},
        "section_4_domain_shift": sec4,
        "section_5_within_run_upper_bound_NOT_REPORTABLE": sec5,
        "section_6_candidate_fixes": {
            "a_per_run_robust_norm_TRANSDUCTIVE": cand_a,
            "b_cutting_condition_residual": cand_b,
            "c_binary_target": {"chance": binary_chance, "results": cand_c},
            "d_longer_windows_2s": {"meta": cand_d_meta, "results": cand_d},
        },
        "section_7_verdict": {
            "verdict": verdict,
            "evidence_tiers": tiers_by_suite,
            "tier_summary_strict": tier_lists,
            "tier_1_macro_f1": tier_1_f1,
            "tier_1_balanced_accuracy": tier_1_ba,
            "unfixed_baselines_p_lt_005_vs_perm_null": unfixed_sig,
            "candidate_fixes_p_lt_005_vs_perm_null": fix_hits,
            "headline_metric_set_night_2r": headline_metric_set,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_diagnosis_markdown(
        payload, repo_root=REPO_ROOT, output_json=output_json, report_md=report_md
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TARANG DEV-only cross-run learnability diagnosis")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "data" / "raw" / "msm")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "diagnostics" / "dev_diagnosis.json",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=REPO_ROOT / ".brain" / "DIAGNOSIS.md",
    )
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--n-null-draws", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    res = run_full_diagnosis(
        raw_root=args.raw_root,
        data_dir=args.data_dir,
        output_json=args.output_json,
        report_md=args.report_md,
        n_permutations=args.n_permutations,
        n_null_draws=args.n_null_draws,
        max_workers=args.max_workers,
        seed=args.seed,
    )
    print(json.dumps(res["section_7_verdict"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
