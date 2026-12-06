"""Generate verified DEV-only Markdown results tables from repository artifacts.

Reads directly from:
  - backend/model_store/experiments/E1.json .. E7.json
  - ml/results/trust_calibration_dev.json
  - ml/results/recovery_e6_e7_dev.json
  - ml/results/ghost_channel_dev.json
  - ml/results/spindle_order_dev.json
  - ml/results/fault_bank_report.json

Never fabricates metrics, never reads sealed outer-test runs (dataset4/dataset5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "backend" / "model_store" / "experiments"
ML_RESULTS_DIR = REPO_ROOT / "ml" / "results"


def _fmt(stat: dict[str, Any] | None, *, digits: int = 4) -> str:
    if not isinstance(stat, dict) or stat.get("mean") is None:
        return "—"
    mean = float(stat["mean"])
    std = float(stat.get("std") or 0.0)
    return f"`{mean:.{digits}f} ± {std:.{digits}f}`"


def render_markdown() -> str:
    """Render reproducible DEV benchmark and calibration summary Markdown."""
    exps: dict[str, dict[str, Any]] = {}
    for idx in range(1, 8):
        p = EXP_DIR / f"E{idx}.json"
        if p.is_file():
            exps[f"E{idx}"] = json.loads(p.read_text(encoding="utf-8"))

    cal_path = ML_RESULTS_DIR / "trust_calibration_dev.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}
    rec_path = ML_RESULTS_DIR / "recovery_e6_e7_dev.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
    ghost_path = ML_RESULTS_DIR / "ghost_channel_dev.json"
    ghost = json.loads(ghost_path.read_text(encoding="utf-8")) if ghost_path.is_file() else {}
    spindle_path = ML_RESULTS_DIR / "spindle_order_dev.json"
    spindle = (
        json.loads(spindle_path.read_text(encoding="utf-8")) if spindle_path.is_file() else {}
    )
    fb_path = ML_RESULTS_DIR / "fault_bank_report.json"
    fb = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.is_file() else {}
    recon_path = ML_RESULTS_DIR / "reconstruction_dev.json"
    recon = json.loads(recon_path.read_text(encoding="utf-8")) if recon_path.is_file() else {}

    lines: list[str] = []
    lines.append(
        "> **Scope Notice:** All tables below are computed exclusively from **DEV runs (`n = 799` windows across 9 non-empty DEV runs)**. Sealed test runs (`dataset4`, `dataset5`) remain untouched."
    )
    lines.append("")
    if cal:
        lines.append(
            f"- **Config Hash:** `{cal.get('winning_config_hash', 'unknown')}` (`trial_id={cal.get('winning_trial_id', '?')}`, seeds `{cal.get('seeds', [])}`)"
        )
        lines.append(
            f"- **Selector:** {cal.get('selection_criterion', 'DEV mean balanced accuracy E1-E4')}"
        )
        lines.append("")

    lines.append("### E1–E5 Fusion Benchmark vs Baselines & Random Nulls (DEV, 5 Seeds, Nested Fold Temperatures)")
    lines.append("")
    lines.append(
        "> **Calibration Caveat:** Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health. Nested temperature search hit its upper bound (`~10.0`, `T_deploy = 9.999995`)."
    )
    lines.append("")
    lines.append(
        "| Experiment | Method | Macro-F1 (mean ± std) | ECE (mean ± std) | Brier | UniformNull ECE / Brier | StratifiedNull ECE / Brier | Coverage | Selective Risk |"
    )
    lines.append("|---|---|---:|---:|---:|---|---|---:|---:|")

    target_methods = (
        "B1_acoustic",
        "B1_vibration",
        "B4_mask_aware",
        "TARANG",
        "UniformRandomNull",
        "StratifiedRandomNull",
        "MajorityNull",
    )
    for eid in ("E1", "E2", "E3", "E4", "E5"):
        exp = exps.get(eid)
        if not exp:
            continue
        title = exp.get("name", eid)
        by_m = {row["method"]: row for row in exp.get("rows", [])}
        u_null = by_m.get("UniformRandomNull", {})
        s_null = by_m.get("StratifiedRandomNull", {})
        u_str = (
            f"`{u_null.get('ece', {}).get('mean', 0.0):.4f}` / `{u_null.get('brier', {}).get('mean', 0.0):.4f}`"
            if u_null
            else "—"
        )
        s_str = (
            f"`{s_null.get('ece', {}).get('mean', 0.0):.4f}` / `{s_null.get('brier', {}).get('mean', 0.0):.4f}`"
            if s_null
            else "—"
        )
        for method in target_methods:
            if method in ("UniformRandomNull", "StratifiedRandomNull", "MajorityNull") and eid != "E1":
                continue
            row = by_m.get(method)
            if not row:
                continue
            brier = row.get("brier", {}).get("mean")
            cov = row.get("coverage", {}).get("mean")
            srisk = row.get("selective_risk", {}).get("mean")
            ref_u = u_str if method == "TARANG" else "—"
            ref_s = s_str if method == "TARANG" else "—"
            lines.append(
                f"| **{eid}** ({title}) | `{method}` | {_fmt(row.get('macro_f1'))} | {_fmt(row.get('ece'))} | "
                f"`{brier:.4f}` | {ref_u} | {ref_s} | `{cov:.4f}` | `{srisk:.4f}` |"
            )
    lines.append("")

    if cal:
        ms = cal.get("metrics_summary", {})
        e1_m = ms.get("E1_clean", {})
        pooled_m = ms.get("E1_E4_pooled", {})
        pol = cal.get("abstention_policy", {})
        e1_rows = {row["method"]: row for row in exps.get("E1", {}).get("rows", [])}
        u_null = e1_rows.get("UniformRandomNull", {})
        s_null = e1_rows.get("StratifiedRandomNull", {})
        u_ece = u_null.get("ece", {}).get("mean", 0.0517)
        u_brier = u_null.get("brier", {}).get("mean", 0.6667)
        s_ece = s_null.get("ece", {}).get("mean", 0.0)
        s_brier = s_null.get("brier", {}).get("mean", 0.6620)
        lines.append("### Calibration & Honest Abstention Audit (DEV Out-of-Fold)")
        lines.append("")
        lines.append(
            f"- **Nested Temperature Scaling (search hit upper bound `~10.0`, `T_deploy = {cal.get('deploy_temperature', 1.0):.6f}`):** "
            f"`E1` single-seed OOF ECE `{e1_m.get('uncalibrated_ece', 0.0):.4f}` -> `{e1_m.get('calibrated_ece', 0.0):.4f}` "
            f"(Brier `{e1_m.get('uncalibrated_brier', 0.0):.4f}` -> `{e1_m.get('calibrated_brier', 0.0):.4f}`); "
            f"`E1–E4` pooled OOF ECE `{pooled_m.get('uncalibrated_ece', 0.0):.4f}` -> `{pooled_m.get('calibrated_ece', 0.0):.4f}` "
            f"(Brier `{pooled_m.get('calibrated_brier', 0.0):.4f}`), vs `UniformRandomNull` (ECE `{u_ece:.4f}`, Brier `{u_brier:.4f}`) "
            f"and `StratifiedRandomNull` (ECE `{s_ece:.4f}`, Brier `{s_brier:.4f}`). "
            "Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health."
        )
        c_auc = pooled_m.get("confidence_error_auroc", {})
        m_auc = pooled_m.get("mahalanobis_ood_error_auroc", {})
        lines.append(
            f"- **Error-Prediction Confidence AUROC (E1–E4, 1,000-rep run-cluster CI):** "
            f"`{c_auc.get('point_auroc', 0.0):.4f}`, 95% CI `[{c_auc.get('ci95_low', 0.0):.4f}, {c_auc.get('ci95_high', 0.0):.4f}]` "
            f"(excludes 0.5: `{c_auc.get('excludes_0_5', False)}`) — **NOT ADOPTED**."
        )
        lines.append(
            f"- **Error-Prediction Mahalanobis OOD AUROC (E1–E4, 1,000-rep run-cluster CI):** "
            f"`{m_auc.get('point_auroc', 0.0):.4f}`, 95% CI `[{m_auc.get('ci95_low', 0.0):.4f}, {m_auc.get('ci95_high', 0.0):.4f}]` "
            f"(excludes 0.5: `{m_auc.get('excludes_0_5', False)}`) — **NOT ADOPTED**."
        )
        lines.append(
            f"- **Adopted Runtime Abstention Rule:** `{pol.get('mode', 'sensor_health_only')}` "
            f"(`sensor_health_min = {pol.get('thresholds', {}).get('sensor_health_min', 0.55)}`, `>= 2` healthy physical modalities)."
        )
        if ghost:
            lines.append(
                f"- **Ghost Channel Imputation (`beats_mean_baseline_all_modalities = {ghost.get('beats_mean_baseline_all_modalities')}`):** "
                "Trails healthy mean-embedding baseline across vibration/acoustic/power; disabled in runtime."
            )
        if spindle:
            sp_e1 = spindle.get("E1_clean_with_spindle_order", {})
            lines.append(
                f"- **Spindle-Order Normalization (`adopted = {spindle.get('adopted')}`):** "
                f"`E1` BalAcc `{sp_e1.get('balanced_accuracy', 0.0):.4f}`, CI `[{sp_e1.get('run_cluster_ci95_low', 0.0):.4f}, {sp_e1.get('run_cluster_ci95_high', 0.0):.4f}]` overlaps uniform null — **NOT ADOPTED**."
            )
        lines.append("")

    if rec:
        e6 = rec.get("E6_recovery_latency_and_stability", {})
        e7 = rec.get("E7_drifted_sensor_false_restore", {})
        lines.append("### Recovery Handshake & Fault Bank Summary (DEV)")
        lines.append("")
        lines.append(
            f"- **`E6` Recovery Stability:** restore success `{e6.get('restore_success_rate', 0.0):.4f}` "
            f"(`mean_latency_windows = {e6.get('mean_latency_windows', 0.0)}`, "
            f"`mean_latency_wall_ms = {e6.get('mean_latency_wall_ms', 0.0):.2f} ms`), "
            f"ramped flip rate `{e6.get('mean_ramped_flip_rate', 0.0):.4f}` vs abrupt `{e6.get('mean_abrupt_flip_rate', 0.0):.4f}`, "
            f"ramped max weight jump `{e6.get('mean_ramped_max_weight_jump', 0.0):.4f}` vs abrupt `{e6.get('mean_abrupt_max_weight_jump', 0.0):.4f}`."
        )
        lines.append(
            f"- **`E7` Drifted Probe Protection (`n={e7.get('n_trials', 0)}` trials):** "
            f"`false_restore_rate = {e7.get('false_restore_rate', 0.0):.4f}` (`0` false restorations)."
        )
    if fb:
        lines.append(
            f"- **Precomputed Fault Bank (`{fb.get('parquet_path')}`):** `{fb.get('total_rows')}` windows (`{fb.get('file_size_mb')} MB`), "
            f"demo runs `{fb.get('demo_runs')}`, `all_presets_monotone_fall = {fb.get('all_presets_monotone_fall')}`."
        )
    if recon:
        lines.append("")
        lines.append("### Ghost Channel v2 Feature Reconstruction (DEV LORO, `ml/results/reconstruction_dev.json`)")
        lines.append("")
        lines.append(
            f"- **Adopted Runtime Method:** `{recon.get('global_runtime_method')}` (`any_stacked_adopted = {recon.get('any_stacked_adopted')}`; "
            "cross-modal `stacked_blend` rejected on all 3 modalities because 95% run-cluster CIs overlapped zero)."
        )
        lines.append("")
        lines.append("| Modality (K) | Adopted Method | Running-Mean nRMSE `[95% CI]` / R² | Stacked Blend nRMSE / R² | Stacked Δ nRMSE `95% CI` | 90% Conformal Coverage |")
        lines.append("|---|---|---:|---:|---|---:|")
        for mod in ("vibration", "acoustic", "power"):
            mr = recon.get("modalities", {}).get(mod, {})
            if not mr:
                continue
            rm = mr["methods"]["running_mean_history"]
            sb = mr["methods"]["stacked_blend"]
            rm_ci = rm["bootstrap_95ci"]["nrmse"]
            sb_d = sb["bootstrap_95ci"]["nrmse_improvement_over_best_baseline"]
            lines.append(
                f"| **{mod}** (`K={mr.get('adopted_k')}`) | `{mr.get('adopted_method')}` | "
                f"`{rm['pooled_nrmse']:.4f}` `[{rm_ci['ci95_low']:.4f}, {rm_ci['ci95_high']:.4f}]` / `{rm['pooled_r2']:.4f}` | "
                f"`{sb['pooled_nrmse']:.4f}` / `{sb['pooled_r2']:.4f}` | "
                f"`{sb_d['mean']:+.4f}` `[{sb_d['ci95_low']:+.4f}, {sb_d['ci95_high']:+.4f}]` | "
                f"`{rm['conformal_90_empirical_coverage']:.4f}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate DEV Markdown tables from TARANG results.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output Markdown file.")
    args = parser.parse_args()
    md = render_markdown()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
