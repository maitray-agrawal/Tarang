"""Markdown report formatter for DEV cross-run learnability diagnosis."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_boot(b: dict[str, Any], key: str, obs: float | None) -> str:
    if obs is None:
        return "—"
    sub = b.get(key)
    if not sub or sub.get("valid_replicates", 0) == 0:
        return f"**{obs:.4f}**"
    return f"**{obs:.4f}** [{sub['ci95_low']:.4f}, {sub['ci95_high']:.4f}]"


def _null_rows_3class(chance: dict[str, Any]) -> list[str]:
    maj = chance["majority_class"]
    strat = chance["stratified_random"]
    unif = chance["uniform_random"]
    th = chance.get(
        "theoretical_chance",
        {
            "balanced_accuracy": 1.0 / 3.0,
            "uniform_macro_f1": 1.0 / 3.0,
            "ovr_auroc": 0.5,
        },
    )
    return [
        f"| *Null: Majority-class OOF* | {maj['pooled_balanced_accuracy']:.4f} | "
        f"{maj['pooled_macro_f1']:.4f} | — | — | — | — | — |",
        f"| *Null: Stratified random ({strat['n_draws']} draws)* | "
        f"{strat['pooled_balanced_accuracy_mean']:.4f} "
        f"[{strat['pooled_balanced_accuracy_ci95_low']:.4f}, "
        f"{strat['pooled_balanced_accuracy_ci95_high']:.4f}] | "
        f"{strat['pooled_macro_f1_mean']:.4f} "
        f"[{strat['pooled_macro_f1_ci95_low']:.4f}, "
        f"{strat['pooled_macro_f1_ci95_high']:.4f}] | "
        f"{strat['ovr_auroc_chance']:.4f} | — | — | — | — |",
        f"| *Null: Uniform 1/3 random ({unif['n_draws']} draws)* | "
        f"{unif['pooled_balanced_accuracy_mean']:.4f} "
        f"[{unif['pooled_balanced_accuracy_ci95_low']:.4f}, "
        f"{unif['pooled_balanced_accuracy_ci95_high']:.4f}] | "
        f"{unif['pooled_macro_f1_mean']:.4f} "
        f"[{unif['pooled_macro_f1_ci95_low']:.4f}, "
        f"{unif['pooled_macro_f1_ci95_high']:.4f}] | "
        f"{unif['ovr_auroc_chance']:.4f} | — | — | — | — |",
        f"| *Null: Theoretical chance (1/K)* | {th['balanced_accuracy']:.4f} | "
        f"{th['uniform_macro_f1']:.4f} | {th['ovr_auroc']:.4f} | — | — | — | — |",
    ]


def _fmt_paired(paired_blk: dict[str, Any], unit_key: str, metric_key: str) -> str:
    d = paired_blk[unit_key][metric_key]
    return (
        f"{d['mean_delta']:+.4f} ± {d['std_delta']:.4f} "
        f"({d['wins']}W/{d['ties']}T/{d['losses']}L)"
    )


def _fmt_cm(cm_obj: dict[str, Any]) -> str:
    lbls = cm_obj["labels"]
    mat = cm_obj["matrix"]
    sep = "|---|" + "|".join(["---"] * len(lbls)) + "|"
    header = "| true \\ pred | " + " | ".join(lbls) + " |\n" + sep
    lines = [header]
    for i, r_lbl in enumerate(lbls):
        lines.append(f"| **{r_lbl}** | " + " | ".join(str(x) for x in mat[i]) + " |")
    return "\n".join(lines)


def write_diagnosis_markdown(
    p: dict[str, Any],
    *,
    repo_root: Path,
    output_json: Path,
    report_md: Path,
) -> None:
    """Render `.brain/DIAGNOSIS.md` from verified diagnostic JSON payload."""
    sec1 = p["section_1_run_table_confounding"]
    sec23 = p["section_2_3_chance_and_baselines"]
    sec4 = p["section_4_domain_shift"]
    sec5 = p["section_5_within_run_upper_bound_NOT_REPORTABLE"]
    sec6 = p["section_6_candidate_fixes"]
    sec7 = p["section_7_verdict"]

    try:
        json_rel = output_json.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        json_rel = output_json.as_posix()
    lines: list[str] = [
        "# TARANG Cross-Run Learnability Diagnosis (DEV Runs Only)",
        "",
        f"**Generated (UTC):** {p['generated_at_utc']}  ",
        "**Data Scope:** Strictly DEV (`train+val`, 10 runs, `n=799` 1.0s windows). "
        "`dataset4` & `dataset5` never read.  ",
        f"**Machine-readable JSON:** `{json_rel}`  ",
        "**Code:** `ml/diagnostics/run_diagnosis.py`, `ml/diagnostics/core.py`, "
        "`ml/baselines.py`  ",
        "",
        f"## Verdict: **{sec7['verdict']}**",
        "",
        "---",
        "",
        "## 1. DEV Run / Class Table & Cutting-Condition Confounding",
        "",
        "| Run | Split | Windows | `normal` | `abnormal` | `defective_tool` | "
        "Tool | Workpiece | RPM (`N`) | Feed (`F` mm/s) | Mean RPM | Mean Watt |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sec1["run_table"]:
        tools_s = ",".join(r["tools"])
        wp_s = ",".join(r["workpieces"])
        lines.append(
            f"| `{r['run_id']}` | {r['split']} | {r['total_windows']} | "
            f"{r['normal']} | {r['abnormal']} | {r['defective_tool']} | "
            f"{tools_s} | {wp_s} | {r['spindle_N_values']} | {r['feed_F_values']} | "
            f"{r['ctx_spindle_rpm_mean']} | {r['pwr_watt_mean']} |"
        )

    cf = sec1["confounding"]
    lines.extend(
        [
            "",
            f"- **Run composition:** `{cf['single_class_run_count']}` single-class DEV runs "
            "(`dataset1`, `dataset2`, `dataset3`, `dataset19`), "
            f"`{cf['multi_class_run_count']}` two-class DEV runs "
            "(`dataset16`, `dataset17`, `dataset18`, `dataset26`, `dataset27`), "
            f"`{cf['empty_run_count']}` run with 0 windows >=1s (`dataset15`).",
            "- **Confounding metrics (Cramér's V over 799 DEV windows):**",
            f"  - `run_id` vs class: **{cf['cramers_v_run_id_vs_class']}**",
            f"  - `tool` vs class: **{cf['cramers_v_tool_vs_class']}** "
            "(100% of `defective_tool` windows come from worn tools `B*`, `D*`, `E*`)",
            f"  - `workpiece` vs class: **{cf['cramers_v_workpiece_vs_class']}**",
            f"  - `(ap, ae)` vs class: **{cf['cramers_v_ap_ae_vs_class']}**",
            "  - Cross-run class Macro-F1 using cutting conditions alone "
            "(`ctx_spindle_rpm_*`, `ctx_feed_mm_s_*`): "
            f"**{cf['cutting_conditions_only_cross_run_macro_f1']}**",
            "",
            "---",
            "",
            "## 2. Macro-F1 Audit, Confusion Matrices & Fold/Run Uncertainty",
            "",
            "- **How Macro-F1 was computed in `ml/baselines.py`:**",
            "  - `per_fold` metrics called `macro_f1(y_va, y_pred, labels=None)` "
            "(`ml/metrics.py:40`), which averages F1 **only across classes present in that "
            "fold's validation runs**. Folds with 1 or 2 classes inflate per-fold F1.",
            "  - `overall_oof` concatenated all `799` DEV validation windows across the 5 folds "
            "where all 3 classes exist (`normal=225`, `abnormal=273`, `defective_tool=301`), "
            "yielding true **3-class pooled Macro-F1**.",
            "  - **Why HGB had `seed_std = 0.0000`:** `HistGradientBoostingClassifier` on "
            "`n=633..1900` rows (<10k subsampling threshold) with `max_features=1.0` is fully "
            "deterministic across `random_state` seeds. True uncertainty comes from "
            "**across-fold** `std` (`ddof=1`) and **run-cluster bootstrap** (1,000 resamples).",
            "",
            "| Method | Balanced Acc [95% CI] | Pooled 3-Class Macro-F1 [95% CI] | "
            "OvR AUROC [95% CI] | Per-Fold F1 (fixed 3 cls) | "
            "Recall `normal` [CI] | Recall `abnormal` [CI] | Recall `defective_tool` [CI] |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for m_name in (
        "B1_vibration",
        "B1_acoustic",
        "B1_power",
        "B2_early_fusion",
        "B3_late_fusion",
        "B4_mask_aware",
    ):
        d = sec23["baselines"][m_name]
        bt = d["run_cluster_bootstrap"]
        pc = d["per_class"]
        pcr = bt["per_class_recall"]
        f_fix = f"{d['fold_fixed_macro_f1_mean']:.4f} ± {d['fold_fixed_macro_f1_std']:.4f}"
        lines.append(
            f"| `{m_name}` | "
            f"{_fmt_boot(bt, 'balanced_accuracy', d['pooled_oof_balanced_accuracy'])} | "
            f"{_fmt_boot(bt, 'macro_f1', d['pooled_oof_macro_f1'])} | "
            f"{_fmt_boot(bt, 'ovr_auroc', d['pooled_oof_ovr_auroc'])} | "
            f"{f_fix} | "
            f"{_fmt_boot(pcr, 'normal', pc['normal']['recall'])} | "
            f"{_fmt_boot(pcr, 'abnormal', pc['abnormal']['recall'])} | "
            f"{_fmt_boot(pcr, 'defective_tool', pc['defective_tool']['recall'])} |"
        )
    lines.extend(_null_rows_3class(sec23["chance"]))

    lines.extend(
        [
            "",
            "### Paired Fold (`n=5`) & Run (`n=9`) Comparisons "
            "(Baselines vs Stratified Null & `B4_mask_aware`)",
            "",
            "| Method | Fold Δ BalAcc vs Strat Null | Fold Δ Macro-F1 vs Strat Null | "
            "Run Δ BalAcc vs Strat Null | Fold Δ BalAcc vs B4 | Run Δ BalAcc vs B4 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for m_name in (
        "B1_vibration",
        "B1_acoustic",
        "B1_power",
        "B2_early_fusion",
        "B3_late_fusion",
        "B4_mask_aware",
    ):
        pcmp = sec23["baselines"][m_name]["paired_comparisons"]
        vs_n = pcmp["vs_stratified_null"]
        vs_b4 = pcmp["vs_B4_mask_aware"]
        lines.append(
            f"| `{m_name}` | "
            f"{_fmt_paired(vs_n, 'by_fold', 'balanced_accuracy')} | "
            f"{_fmt_paired(vs_n, 'by_fold', 'fixed_classes_macro_f1')} | "
            f"{_fmt_paired(vs_n, 'by_run', 'balanced_accuracy')} | "
            f"{_fmt_paired(vs_b4, 'by_fold', 'balanced_accuracy')} | "
            f"{_fmt_paired(vs_b4, 'by_run', 'balanced_accuracy')} |"
        )

    lines.extend(["", "### Confusion Matrices (Pooled DEV OOF, n=799)", ""])
    for m_name in (
        "B1_vibration",
        "B1_acoustic",
        "B1_power",
        "B2_early_fusion",
        "B3_late_fusion",
        "B4_mask_aware",
    ):
        cm_md = _fmt_cm(sec23["baselines"][m_name]["confusion_matrix"])
        lines.extend([f"**`{m_name}`**:", "", cm_md, ""])

    maj = sec23["chance"]["majority_class"]
    rand = sec23["chance"]["stratified_random"]
    unif = sec23["chance"]["uniform_random"]
    lines.extend(
        [
            "---",
            "",
            f"## 3. Random Nulls ({rand['n_draws']} Draws) & 200-Permutation Null",
            "",
            "- **Why permutation-null Macro-F1 is ~0.19–0.20 instead of ~0.33:** Label-shuffled "
            "training folds lead fitted HGB models to collapse toward majority-class predictions "
            "on skewed folds. Uniform-random 3-class prediction scores ~0.33 Macro-F1 / Balanced "
            "Accuracy; therefore, beating the ~0.19 permutation null alone does **not** establish "
            "useful above-chance classification when run-cluster 95% CIs still include ~0.33.",
            f"- **Majority-class baseline (5-fold OOF):** BalAcc = "
            f"**{maj['pooled_balanced_accuracy']:.4f}**, Macro-F1 = "
            f"**{maj['pooled_macro_f1']:.4f}**, Accuracy = **{maj['accuracy']:.4f}**",
            f"- **Stratified random ({rand['n_draws']} draws):** BalAcc = "
            f"**{rand['pooled_balanced_accuracy_mean']:.4f} ± "
            f"{rand['pooled_balanced_accuracy_std']:.4f}** "
            f"[{rand['pooled_balanced_accuracy_ci95_low']:.4f}, "
            f"{rand['pooled_balanced_accuracy_ci95_high']:.4f}], "
            f"Macro-F1 = **{rand['pooled_macro_f1_mean']:.4f} ± "
            f"{rand['pooled_macro_f1_std']:.4f}** "
            f"[{rand['pooled_macro_f1_ci95_low']:.4f}, "
            f"{rand['pooled_macro_f1_ci95_high']:.4f}]",
            f"- **Uniform 1/3 random ({unif['n_draws']} draws):** BalAcc = "
            f"**{unif['pooled_balanced_accuracy_mean']:.4f} ± "
            f"{unif['pooled_balanced_accuracy_std']:.4f}** "
            f"[{unif['pooled_balanced_accuracy_ci95_low']:.4f}, "
            f"{unif['pooled_balanced_accuracy_ci95_high']:.4f}], "
            f"Macro-F1 = **{unif['pooled_macro_f1_mean']:.4f} ± "
            f"{unif['pooled_macro_f1_std']:.4f}** "
            f"[{unif['pooled_macro_f1_ci95_low']:.4f}, "
            f"{unif['pooled_macro_f1_ci95_high']:.4f}]",
            "",
            "| Method | Observed OOF F1 [95% CI] | Perm Null Mean ± Std | Null 95th Pct | "
            "Permutations >= Obs | **p-value (vs label-shuffle)** |",
            "|---|---|---|---|---|---|",
        ]
    )
    for m_name in (
        "B1_vibration",
        "B1_acoustic",
        "B1_power",
        "B2_early_fusion",
        "B4_mask_aware",
    ):
        d = sec23["baselines"][m_name]
        pn = d["permutation_null"]
        lines.append(
            f"| `{m_name}` | "
            f"{_fmt_boot(d['run_cluster_bootstrap'], 'macro_f1', d['pooled_oof_macro_f1'])} | "
            f"{pn['null_mean']:.4f} ± {pn['null_std']:.4f} | {pn['null_p95']:.4f} | "
            f"{pn['exceed_count']}/{pn['n_permutations']} | **{pn['p_value']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Domain Shift (`run_id` Predictability & ANOVA $\\eta^2$)",
            "",
            "| Feature Set | # Features | 5-Fold Run-ID Accuracy (Chance=0.1111) | "
            "Run-ID Macro-F1 |",
            "|---|---|---|---|",
        ]
    )
    for k, r in sec4["run_id_prediction_window_cv"].items():
        lines.append(
            f"| `{k}` | {r['n_features']} | **{r['accuracy']:.4f}** | "
            f"**{r['macro_f1']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "| Modality Group | Mean $\\eta^2_{\\text{run}}$ | Mean $\\eta^2_{\\text{class}}$ | "
            "Max $\\eta^2_{\\text{run}}$ | Max $\\eta^2_{\\text{class}}$ |",
            "|---|---|---|---|---|",
        ]
    )
    for grp, r in sec4["eta_squared_by_modality"].items():
        lines.append(
            f"| `{grp}` | **{r['mean_eta2_run']:.4f}** | {r['mean_eta2_class']:.4f} | "
            f"{r['max_eta2_run']:.4f} | {r['max_eta2_class']:.4f} |"
        )

    lines.extend(
        [
            "",
            "**Top 10 features by $\\eta^2_{\\text{run}}$ (run-signature dominance):**",
            "",
            "| Feature | Group | $\\eta^2_{\\text{run}}$ | $\\eta^2_{\\text{class}}$ | "
            "Run/Class Ratio |",
            "|---|---|---|---|---|",
        ]
    )
    for row in sec4["top_15_by_eta2_run"][:10]:
        lines.append(
            f"| `{row['feature']}` | {row['group']} | {row['eta2_run']:.4f} | "
            f"{row['eta2_class']:.4f} | {row['ratio_run_over_class']}x |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Upper-Bound Diagnostic (**NOT REPORTABLE** — Within-Run Stratified CV)",
            "",
            f"> **{sec5['warning']}**",
            "",
            "| Multi-Class Run | Windows | Classes | CV Folds | "
            "B1 Vib F1 | B1 Aco F1 | B1 Pwr F1 | B2 Early F1 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in sec5["per_multiclass_run"]:
        sc = r["within_run_macro_f1"]
        lines.append(
            f"| `{r['run_id']}` | {r['n_windows']} | {r['classes']} | {r['cv_folds']} | "
            f"{sc['B1_vibration']:.4f} | {sc['B1_acoustic']:.4f} | {sc['B1_power']:.4f} | "
            f"**{sc['B2_early_fusion']:.4f}** |"
        )
    ps = sec5["pooled_multiclass_runs_window_cv"]
    lines.append(
        f"| **Pooled multi-class runs** | — | 3 classes | 5 | "
        f"{ps['B1_vibration']:.4f} | {ps['B1_acoustic']:.4f} | "
        f"{ps['B1_power']:.4f} | **{ps['B2_early_fusion']:.4f}** |"
    )

    def _add_3class_candidate_table(
        title: str,
        note: str,
        results: dict[str, Any],
        chance_obj: dict[str, Any],
        *,
        include_paired: bool = True,
    ) -> None:
        lines.extend(
            [
                "",
                title,
                note,
                "",
                "| Method | Balanced Acc [95% CI] | Pooled Macro-F1 [95% CI] | "
                "OvR AUROC [95% CI] | Recall `normal` | Recall `abnormal` | "
                "Recall `defective_tool` | Perm Null F1 (p-val) |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for m, r in results.items():
            bt = r["run_cluster_bootstrap"]
            pc = r["per_class"]
            pn = r["permutation_null"]
            lines.append(
                f"| `{m}` | "
                f"{_fmt_boot(bt, 'balanced_accuracy', r['pooled_oof_balanced_accuracy'])} | "
                f"{_fmt_boot(bt, 'macro_f1', r['pooled_oof_macro_f1'])} | "
                f"{_fmt_boot(bt, 'ovr_auroc', r['pooled_oof_ovr_auroc'])} | "
                f"{pc['normal']['recall']:.4f} | {pc['abnormal']['recall']:.4f} | "
                f"{pc['defective_tool']['recall']:.4f} | "
                f"{pn['null_mean']:.4f} (p={pn['p_value']:.4f}) |"
            )
        lines.extend(_null_rows_3class(chance_obj))
        if include_paired and any("paired_comparisons" in r for r in results.values()):
            lines.extend(
                [
                    "",
                    "| Method (Paired Deltas) | Fold Δ BalAcc vs Strat Null | "
                    "Run Δ BalAcc vs Strat Null | Fold Δ BalAcc vs B4 | Run Δ BalAcc vs B4 |",
                    "|---|---|---|---|---|",
                ]
            )
            for m, r in results.items():
                pcmp = r.get("paired_comparisons", {})
                vs_n = pcmp.get("vs_stratified_null")
                vs_b4 = pcmp.get("vs_B4_mask_aware")
                b4_f = _fmt_paired(vs_b4, "by_fold", "balanced_accuracy") if vs_b4 else "—"
                b4_r = _fmt_paired(vs_b4, "by_run", "balanced_accuracy") if vs_b4 else "—"
                n_f = _fmt_paired(vs_n, "by_fold", "balanced_accuracy") if vs_n else "—"
                n_r = _fmt_paired(vs_n, "by_run", "balanced_accuracy") if vs_n else "—"
                lines.append(f"| `{m}` | {n_f} | {n_r} | {b4_f} | {b4_r} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Candidate Fixes (Identical 5-Fold Group Protocol + 1,000-Draw Random Nulls)",
        ]
    )
    _add_3class_candidate_table(
        "### (a) Per-run robust normalization (`median / IQR`) — **TRANSDUCTIVE**",
        "- Computes `(x - median_run) / IQR_run` over each run's windows "
        "(deployment requires a causal warmup / reference-cut buffer before inference).",
        sec6["a_per_run_robust_norm_TRANSDUCTIVE"],
        sec23["chance"],
    )
    _add_3class_candidate_table(
        "### (b) Conditioning on cutting condition (Causal train-fit Ridge residualization)",
        "- Fits `StandardScaler` + `Ridge(alpha=10.0)` strictly inside each fold's `train_runs` "
        "predicting physical features from `[ctx_spindle_rpm_*, ctx_feed_mm_s_*]`; evaluates "
        "residualized features (`B2_early_fusion` keeps all 3 physical blocks residualized).",
        sec6["b_cutting_condition_residual"],
        sec23["chance"],
    )

    # Binary gate (c) with prevalence, 0.5000 chance, 1000-draw binary nulls, and paired checks
    cand_c_blk = sec6["c_binary_target"]
    b_ch = cand_c_blk["chance"]
    b_prev = b_ch["prevalence"]
    b_maj = b_ch["majority_class"]
    b_strat = b_ch["stratified_random"]
    b_unif = b_ch["uniform_random"]
    b_th = b_ch["theoretical_chance"]
    lines.extend(
        [
            "",
            "### (c) Binary Gate (`normal` vs `not_normal` [`abnormal + defective_tool`])",
            f"- **Class prevalence (n=799 DEV windows):** "
            f"`normal` = {b_prev['normal']['count']}/799 "
            f"(**{b_prev['normal']['fraction']:.4f}**), `not_normal` = "
            f"{b_prev['not_normal']['count']}/799 (**{b_prev['not_normal']['fraction']:.4f}**).",
            "- **Binary chance baselines:** Theoretical chance = **0.5000** for Balanced Accuracy "
            "and AUROC; Stratified random (1000 draws) Macro-F1 = "
            f"**{b_strat['pooled_macro_f1_mean']:.4f}**, BalAcc = "
            f"**{b_strat['pooled_balanced_accuracy_mean']:.4f}**; Uniform 50/50 (1000 draws) "
            f"Macro-F1 = **{b_unif['pooled_macro_f1_mean']:.4f}**, BalAcc = "
            f"**{b_unif['pooled_balanced_accuracy_mean']:.4f}**.",
            "",
            "| Method | Balanced Acc [95% CI] | Macro-F1 [95% CI] | OvR AUROC [95% CI] | "
            "PR-AUC | Recall `normal` [CI] | Recall `not_normal` [CI] |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for m, r in cand_c_blk["results"].items():
        bt = r["run_cluster_bootstrap"]
        pc = r["per_class"]
        pcr = bt["per_class_recall"]
        lines.append(
            f"| `{m}` | "
            f"{_fmt_boot(bt, 'balanced_accuracy', r['pooled_oof_balanced_accuracy'])} | "
            f"{_fmt_boot(bt, 'macro_f1', r['pooled_oof_macro_f1'])} | "
            f"{_fmt_boot(bt, 'ovr_auroc', r['pooled_oof_ovr_auroc'])} | "
            f"{r['pooled_oof_pr_auc']:.4f} | "
            f"{_fmt_boot(pcr, 'normal', pc['normal']['recall'])} | "
            f"{_fmt_boot(pcr, 'not_normal', pc['not_normal']['recall'])} |"
        )
    lines.extend(
        [
            f"| *Null: Majority-class (`not_normal`)* | {b_maj['pooled_balanced_accuracy']:.4f} | "
            f"{b_maj['pooled_macro_f1']:.4f} | — | {b_prev['not_normal']['fraction']:.4f} | "
            "0.0000 | 1.0000 |",
            f"| *Null: Stratified random ({b_strat['n_draws']} draws)* | "
            f"{b_strat['pooled_balanced_accuracy_mean']:.4f} "
            f"[{b_strat['pooled_balanced_accuracy_ci95_low']:.4f}, "
            f"{b_strat['pooled_balanced_accuracy_ci95_high']:.4f}] | "
            f"{b_strat['pooled_macro_f1_mean']:.4f} "
            f"[{b_strat['pooled_macro_f1_ci95_low']:.4f}, "
            f"{b_strat['pooled_macro_f1_ci95_high']:.4f}] | 0.5000 | — | — | — |",
            f"| *Null: Uniform 50/50 ({b_unif['n_draws']} draws)* | "
            f"{b_unif['pooled_balanced_accuracy_mean']:.4f} "
            f"[{b_unif['pooled_balanced_accuracy_ci95_low']:.4f}, "
            f"{b_unif['pooled_balanced_accuracy_ci95_high']:.4f}] | "
            f"{b_unif['pooled_macro_f1_mean']:.4f} "
            f"[{b_unif['pooled_macro_f1_ci95_low']:.4f}, "
            f"{b_unif['pooled_macro_f1_ci95_high']:.4f}] | 0.5000 | — | — | — |",
            f"| *Null: Binary Chance (0.50)* | {b_th['balanced_accuracy']:.4f} | — | "
            f"{b_th['auroc']:.4f} | — | — | — |",
            "",
            "| Binary Gate Method | Fold Δ BalAcc vs Strat Null | Fold Δ F1 vs Strat Null | "
            "Run Δ BalAcc vs Strat Null |",
            "|---|---|---|---|",
        ]
    )
    for m, r in cand_c_blk["results"].items():
        vs_n = r["paired_comparisons"]["vs_stratified_null"]
        lines.append(
            f"| `{m}` | "
            f"{_fmt_paired(vs_n, 'by_fold', 'balanced_accuracy')} | "
            f"{_fmt_paired(vs_n, 'by_fold', 'fixed_classes_macro_f1')} | "
            f"{_fmt_paired(vs_n, 'by_run', 'balanced_accuracy')} |"
        )

    m2 = sec6["d_longer_windows_2s"]["meta"]
    _add_3class_candidate_table(
        "### (d) Longer windows (`window_s=2.0s`, `hop_s=1.0s`, DEV only)",
        f"- `n={m2['n_windows']}` windows across `{len(m2['run_counts'])}` DEV runs; "
        f"classes=`{m2['class_counts']}`.",
        sec6["d_longer_windows_2s"]["results"],
        m2["chance"],
        include_paired=False,
    )

    tiers_strict = sec7["tier_summary_strict"]
    hm = sec7["headline_metric_set_night_2r"]
    lines.extend(
        [
            "",
            "---",
            "",
            f"## 7. Honest Three-Tier Verdict & Implications: **{sec7['verdict']}**",
            "",
            "### Three Evidence Tiers (Run-Cluster 95% Bootstrap CI vs "
            "Stratified & Uniform 1,000-Draw Random Nulls)",
            "",
            "| Suite :: Method | Macro-F1 [95% CI] | Random Null Max F1 | Macro-F1 Tier | "
            "Balanced Acc [95% CI] | Random Null Max BalAcc | BalAcc Tier |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for suite_name, entries in sec7["evidence_tiers"].items():
        for m, td in entries.items():
            f1_lo, f1_hi = td["macro_f1_ci95"]
            ba_lo, ba_hi = td["balanced_accuracy_ci95"]
            lines.append(
                f"| `{suite_name}::{m}` | {td['observed_macro_f1']:.4f} "
                f"[{f1_lo:.4f}, {f1_hi:.4f}] | "
                f"{td['random_null_macro_f1_ceiling']:.4f} | `{td['macro_f1_tier']}` | "
                f"{td['observed_balanced_accuracy']:.4f} [{ba_lo:.4f}, {ba_hi:.4f}] | "
                f"{td['random_null_balanced_accuracy_ceiling']:.4f} | "
                f"`{td['balanced_accuracy_tier']}` |"
            )

    lines.extend(
        [
            "",
            "- **Tier (i) — Beats random nulls with run-bootstrap 95% CI excluding nulls "
            f"(both Macro-F1 & BalAcc):** `{tiers_strict['tier_1_ci_excludes_nulls']}` "
            f"(`Macro-F1 only`: `{sec7['tier_1_macro_f1']}`, "
            f"`BalAcc only`: `{sec7['tier_1_balanced_accuracy']}`)",
            "- **Tier (ii) — Beats random nulls in point estimate only "
            f"(95% bootstrap CI overlaps nulls):** `{tiers_strict['tier_2_point_only']}`",
            "- **Tier (iii) — Does not beat random nulls even in point estimate:** "
            f"`{tiers_strict['tier_3_does_not_beat_nulls']}`",
            "",
            "### Permitted vs Prohibited Claims",
            "- **Claims TARANG MAY make on `imi_vm20i` DEV evidence:**",
            "  - *Weak cross-run physical signal in acoustic features* (and "
            "cutting-condition-residualized acoustic features), plus *strong within-run "
            "separability* (`NOT REPORTABLE` upper bound when run/temporal identity is fixed).",
            "  - *Severe cross-run domain shift* (`eta2_run` is 2-15x `eta2_class`, `run_id` "
            "~98% predictable) and *tool/run confounding* (100% of `defective_tool` windows "
            "come from worn tools `B*`/`D*`/`E*`, causing 0.00-0.03 cross-run `defective_tool` "
            "recall without calibration/domain adaptation).",
            "  - *Honest abstention (`tarang-dataset-availability-only`), Signal DNA fault "
            "resilience, and Ghost Channel imputation under synthetic/injected sensor faults*.",
            "- **Claims TARANG MAY NOT make on current baselines:**",
            "  - **Do NOT claim an \"accurate cross-run classifier\" or \"generalizable "
            "zero-shot wear detector\".**",
            "  - **Do NOT use label-permutation p < 0.05 alone as proof of useful accuracy** "
            "when uniform/stratified random nulls fall inside the 95% run-cluster bootstrap CI.",
            "  - **Do NOT present the binary `normal`-vs-`not_normal` gate as a high-accuracy "
            "detector** when its Balanced Accuracy / AUROC sits near 0.50–0.65 chance and its "
            "Macro-F1 (~0.45–0.49) is near binary random chance (~0.47–0.50).",
            "",
            "### NIGHT-2R Headline Metric Set (Mandatory in Every Results Table)",
            "- **Primary:** " + " · ".join(hm["primary"]),
            "- **Secondary:** " + " · ".join(hm["secondary"]),
            "- **Null reference lines required in every table:** "
            + " · ".join(hm["required_table_null_lines"]),
        ]
    )

    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
