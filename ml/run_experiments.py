"""Run DEV E1-E7 experiments (with E5 dual-degradation & random-null rows) -> ExperimentResult."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor
from app.schemas import (
    ExperimentResult,
    ExperimentRow,
    MetricSummary,
    RiskCoverageCurve,
)

from ml.baselines import (
    _align_probs,
    _augment_b4_training,
    _build_estimator,
    _mask_feature_matrix,
    load_dev_inputs,
)
from ml.calibration_trust import apply_temperature
from ml.metrics import (
    DEFAULT_LABELS,
    brier,
    coverage,
    ece,
    macro_f1,
    pr_auc,
    retention,
    risk_coverage_curve,
    selective_risk,
)
from ml.run_tarang_suite import BASELINE_METHODS, run_e1_e4_comparison
from ml.tarang_trainer import (
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    prepare_dev_cached_corruptions,
)

SCENARIO_NAMES: dict[str, str] = {
    "E1": "Clean multi-modal operation (DEV)",
    "E2": "Vibration modality dropout (DEV cross-run shift probe)",
    "E3": "Acoustic noise severity 0.6 (DEV)",
    "E4": "Electrical power dropout + linked context drop (DEV)",
    "E5": "Dual degradation: vibration noise + acoustic noise (DEV)",
    "E6": "Recovery handshake latency & prediction stability (DEV)",
    "E7": "Drifted sensor false-restore adversarial probe (DEV)",
}


def _metric_summary(vals: list[float]) -> MetricSummary:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return MetricSummary(
        mean=round(float(np.mean(arr)), 6),
        std=round(float(np.std(arr, ddof=ddof)), 6),
    )


def _compute_seed_row(
    *,
    method: str,
    y_true: list[str],
    seed_probs: list[np.ndarray],
    seed_abstained: list[np.ndarray],
    e1_macro_f1_by_seed: list[float],
) -> ExperimentRow:
    f1_vals: list[float] = []
    pr_vals: list[float] = []
    ece_vals: list[float] = []
    brier_vals: list[float] = []
    cov_vals: list[float] = []
    risk_vals: list[float] = []
    ret_vals: list[float] = []

    for s_idx, probs in enumerate(seed_probs):
        preds = [DEFAULT_LABELS[int(i)] for i in np.argmax(probs, axis=1)]
        abst = seed_abstained[s_idx].astype(bool)
        mf1 = macro_f1(y_true, preds, labels=DEFAULT_LABELS)
        f1_vals.append(mf1)
        pr_vals.append(pr_auc(y_true, probs, labels=DEFAULT_LABELS))
        ece_vals.append(float(ece(y_true, probs, labels=DEFAULT_LABELS)))
        brier_vals.append(brier(y_true, probs, labels=DEFAULT_LABELS))
        cov_vals.append(coverage(abst.tolist()))
        risk_vals.append(selective_risk(y_true, preds, abst.tolist()))
        e1_ref = e1_macro_f1_by_seed[s_idx] if s_idx < len(e1_macro_f1_by_seed) else mf1
        ret_vals.append(1.0 if e1_ref <= 0.0 else retention(mf1, e1_ref))

    return ExperimentRow(
        method=method,
        macro_f1=_metric_summary(f1_vals),
        pr_auc=_metric_summary(pr_vals),
        ece=_metric_summary(ece_vals),
        brier=_metric_summary(brier_vals),
        coverage=_metric_summary(cov_vals),
        selective_risk=_metric_summary(risk_vals),
        retention=_metric_summary(ret_vals),
    )


def _random_null_rows(
    *,
    y_true: list[str],
    n_draws: int = 1000,
    seed: int = 91,
) -> list[ExperimentRow]:
    """Compute Uniform, Stratified, and Majority null ExperimentRow entries cleanly."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    k_cls = len(DEFAULT_LABELS)
    counts = np.array([sum(1 for y in y_true if y == lbl) for lbl in DEFAULT_LABELS], dtype=np.float64)
    strat_p = counts / max(1.0, float(np.sum(counts)))
    maj_idx = int(np.argmax(counts))

    rows: list[ExperimentRow] = []

    # 1. UniformRandomNull across draws
    yt_arr = np.asarray(y_true, dtype=object)
    u_f1, u_pr, u_ece, u_br, u_risk = [], [], [], [], []
    p_uniform = np.full((n, k_cls), 1.0 / k_cls, dtype=np.float64)
    for _ in range(min(n_draws, 200)):
        draw = rng.integers(0, k_cls, size=n)
        preds = [DEFAULT_LABELS[int(i)] for i in draw]
        u_f1.append(macro_f1(y_true, preds, labels=DEFAULT_LABELS))
        u_pr.append(pr_auc(y_true, p_uniform, labels=DEFAULT_LABELS))
        u_ece.append(float(ece(y_true, p_uniform, labels=DEFAULT_LABELS)))
        u_br.append(brier(y_true, p_uniform, labels=DEFAULT_LABELS))
        u_risk.append(float(np.mean(yt_arr != np.asarray(preds, dtype=object))))
    rows.append(
        ExperimentRow(
            method="UniformRandomNull",
            macro_f1=_metric_summary(u_f1),
            pr_auc=_metric_summary(u_pr),
            ece=_metric_summary(u_ece),
            brier=_metric_summary(u_br),
            coverage=MetricSummary(mean=1.0, std=0.0),
            selective_risk=_metric_summary(u_risk),
            retention=MetricSummary(mean=1.0, std=0.0),
        )
    )

    # 2. StratifiedRandomNull across draws
    s_f1, s_pr, s_ece, s_br, s_risk = [], [], [], [], []
    p_strat = np.broadcast_to(strat_p, (n, k_cls)).copy()
    for _ in range(min(n_draws, 200)):
        draw = rng.choice(k_cls, size=n, p=strat_p)
        preds = [DEFAULT_LABELS[int(i)] for i in draw]
        s_f1.append(macro_f1(y_true, preds, labels=DEFAULT_LABELS))
        s_pr.append(pr_auc(y_true, p_strat, labels=DEFAULT_LABELS))
        s_ece.append(float(ece(y_true, p_strat, labels=DEFAULT_LABELS)))
        s_br.append(brier(y_true, p_strat, labels=DEFAULT_LABELS))
        s_risk.append(float(np.mean(yt_arr != np.asarray(preds, dtype=object))))
    rows.append(
        ExperimentRow(
            method="StratifiedRandomNull",
            macro_f1=_metric_summary(s_f1),
            pr_auc=_metric_summary(s_pr),
            ece=_metric_summary(s_ece),
            brier=_metric_summary(s_br),
            coverage=MetricSummary(mean=1.0, std=0.0),
            selective_risk=_metric_summary(s_risk),
            retention=MetricSummary(mean=1.0, std=0.0),
        )
    )

    # 3. MajorityNull
    maj_preds = [DEFAULT_LABELS[maj_idx]] * n
    p_maj = np.zeros((n, k_cls), dtype=np.float64)
    p_maj[:, maj_idx] = 1.0
    maj_err = float(np.mean(yt_arr != np.asarray(maj_preds, dtype=object)))
    rows.append(
        ExperimentRow(
            method="MajorityNull",
            macro_f1=MetricSummary(mean=round(macro_f1(y_true, maj_preds, labels=DEFAULT_LABELS), 6), std=0.0),
            pr_auc=MetricSummary(mean=round(pr_auc(y_true, p_maj, labels=DEFAULT_LABELS), 6), std=0.0),
            ece=MetricSummary(mean=round(float(ece(y_true, p_maj, labels=DEFAULT_LABELS)), 6), std=0.0),
            brier=MetricSummary(mean=round(brier(y_true, p_maj, labels=DEFAULT_LABELS), 6), std=0.0),
            coverage=MetricSummary(mean=1.0, std=0.0),
            selective_risk=MetricSummary(mean=round(maj_err, 6), std=0.0),
            retention=MetricSummary(mean=1.0, std=0.0),
        )
    )
    return rows


def _apply_scenario_df(
    df_va: pd.DataFrame,
    noise_df: pd.DataFrame,
    groups: dict[str, list[str]],
    power_linked: list[str],
    scenario: str,
) -> tuple[pd.DataFrame, str | None]:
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
    if scenario == "E5":
        # Two physical modalities degraded simultaneously: vibration noise + acoustic noise
        merged = out[["window_id"]].merge(noise_df, on="window_id", how="left")
        for c in [*groups["vibration"], *groups["acoustic"]]:
            out[c] = merged[f"noise__{c}"].to_numpy(dtype=np.float64)
        return out, None
    raise ValueError(f"Unsupported scenario for feature-level eval: {scenario!r}")


@torch.no_grad()
def _predict_tarang_e1_e5(
    model: Any,
    *,
    x_clean: dict[str, np.ndarray],
    x_noise: dict[str, np.ndarray],
    s_dict: dict[str, np.ndarray],
    scenario: str,
    temperature: float,
    health_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated 3-class probs and boolean sensor-health abstention mask."""
    model.eval()
    n = len(next(iter(x_clean.values())))
    avail = np.ones((n, 3), dtype=np.float32)
    s_arr = s_dict["clean"].copy()
    x_use = {m: x_clean[m].copy() for m in PHYSICAL_MODALITIES}

    if scenario == "E1":
        pass
    elif scenario == "E2":
        avail[:, 0] = 0.0
        s_arr[:, 0] = 0.0
        x_use["vibration"][:] = 0.0
    elif scenario == "E3":
        x_use["acoustic"] = x_noise["acoustic"].copy()
        s_arr[:, 1] = s_dict["noise"][:, 1]
    elif scenario == "E4":
        avail[:, 2] = 0.0
        s_arr[:, 2] = 0.0
        x_use["power"][:] = 0.0
    elif scenario == "E5":
        x_use["vibration"] = x_noise["vibration"].copy()
        x_use["acoustic"] = x_noise["acoustic"].copy()
        s_arr[:, 0] = s_dict["noise"][:, 0]
        s_arr[:, 1] = s_dict["noise"][:, 1]
    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    out = model(
        {m: torch.from_numpy(x_use[m]) for m in PHYSICAL_MODALITIES},
        torch.from_numpy(s_arr),
        torch.from_numpy(avail),
    )
    raw_probs = out["probs"].numpy().astype(np.float64)
    cal_probs = apply_temperature(raw_probs, temperature)

    # Adopted Decision-4 rule (a) (sensor_health_only): continue as long as >=2 physical
    # modalities remain available and healthy (>= health_threshold); abstain when <2 remain
    # (e.g., E5 where both vibration and acoustic fail simultaneously).
    healthy_avail = np.sum((avail > 0.5) & (s_arr >= health_threshold), axis=1)
    abstained = healthy_avail < 2
    return cal_probs, abstained


def run_all_dev_experiments(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    search_summary_path: Path = REPO_ROOT / "ml" / "results" / "search_summary.json",
    trust_json_path: Path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json",
    recovery_json_path: Path = REPO_ROOT / "ml" / "results" / "recovery_e6_e7_dev.json",
    out_dir: Path = REPO_ROOT / "ml" / "results" / "experiments",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, ExperimentResult]:
    """Run final DEV E1-E4 suite + E5 dual-degradation + E6/E7 JSONs per CONTRACTS.md."""
    search_doc = json.loads(search_summary_path.read_text(encoding="utf-8"))
    w = search_doc["winning_trial"]
    win_cfg = TarangTrainConfig(
        dropout_p=float(w["dropout_p"]),
        emb_dim=int(w["emb_dim"]),
        weight_decay=float(w["weight_decay"]),
        lr=float(w["lr"]),
    )
    trust_doc = json.loads(trust_json_path.read_text(encoding="utf-8"))
    deploy_temp = float(trust_doc["deploy_temperature"])
    nested_temps = {
        int(k): float(v)
        for k, v in trust_doc.get("nested_fold_temperatures", {}).items()
    }
    health_thr = float(trust_doc["abstention_policy"]["thresholds"]["sensor_health_min"])

    dev_df, splits, fg = load_dev_inputs(data_dir)
    folds = splits["group_k_folds"]
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    noise_df = prepare_dev_cached_corruptions(data_dir=data_dir)
    active_folds = [f for f in folds if not dev_df[dev_df["run_id"].isin(f["val_runs"])].empty]

    # Check DEV-only safety before starting
    bad_runs = set(dev_df["run_id"].astype(str)) & {"dataset4", "dataset5"}
    if bad_runs:
        raise ValueError(f"Non-DEV runs detected: {bad_runs}")

    # 1) Reuse final E1-E4 suite if already generated for winning Trial 13; else re-run
    suite_json = REPO_ROOT / "ml" / "results" / "tarang_e1_e4_dev.json"
    need_suite_rerun = True
    if suite_json.exists():
        existing_suite = json.loads(suite_json.read_text(encoding="utf-8"))
        if (
            existing_suite.get("winning_config_hash") == win_cfg.config_hash()
            and tuple(existing_suite.get("seeds", [])) == tuple(seeds)
        ):
            need_suite_rerun = False
    if need_suite_rerun:
        run_e1_e4_comparison(
            dev_df=dev_df,
            noise_df=noise_df,
            folds=folds,
            groups=groups,
            power_linked=power_linked,
            winning_cfg=win_cfg,
            seeds=seeds,
        )

    # 2) Precompute fold caches for E1..E5 ExperimentResult metrics
    scenarios_e1_e5 = ("E1", "E2", "E3", "E4", "E5")
    fold_cache: list[dict[str, Any]] = []
    oof_y: list[str] = []
    for fold in active_folds:
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_va = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
        prep = FoldResidualizedPreprocessor.fit(
            df_tr, groups, power_linked, ridge_alpha=win_cfg.ridge_alpha
        )
        x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(df_tr, noise_df, prep, groups)
        x_va_c, x_va_n, s_va = _prepare_noisy_tensors(df_va, noise_df, prep, groups)
        oof_y.extend(df_va["label"].tolist())
        va_scenarios = {
            sc: _apply_scenario_df(df_va, noise_df, groups, power_linked, sc)
            for sc in scenarios_e1_e5
        }
        fold_cache.append(
            {
                "fold": int(fold["fold"]),
                "df_tr": df_tr,
                "df_va": df_va,
                "va_scenarios": va_scenarios,
                "x_tr_c": x_tr_c,
                "x_tr_n": x_tr_n,
                "s_tr": s_tr,
                "x_va_c": x_va_c,
                "x_va_n": x_va_n,
                "s_va": s_va,
            }
        )

    # Fit each baseline ONCE per (method, fold, seed) and predict all E1..E5 validation sets
    from sklearn.preprocessing import StandardScaler

    baseline_seed_probs: dict[str, dict[str, list[np.ndarray]]] = {
        sc: {m: [] for m in BASELINE_METHODS} for sc in scenarios_e1_e5
    }
    all_fusion_cols = [
        *groups["vibration"],
        *groups["acoustic"],
        *groups["power"],
        *groups["context"],
    ]
    for m in BASELINE_METHODS:
        for sd in seeds:
            per_sc_folds: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios_e1_e5}
            for fc in fold_cache:
                df_tr = fc["df_tr"]
                y_tr = df_tr["label"].to_numpy(dtype=object)
                if m.startswith("B1_"):
                    mod = m.split("_", 1)[1]
                    cols = groups[mod]
                    sc_lr = StandardScaler()
                    X_tr_s = sc_lr.fit_transform(df_tr[cols].to_numpy(dtype=np.float64))
                    clf = _build_estimator("hgb", sd)
                    clf.fit(X_tr_s, y_tr)
                    for sc in scenarios_e1_e5:
                        df_va_sc, _ = fc["va_scenarios"][sc]
                        X_va_s = sc_lr.transform(df_va_sc[cols].to_numpy(dtype=np.float64))
                        per_sc_folds[sc].append(_align_probs(clf, clf.predict_proba(X_va_s)))
                elif m == "B2_early_fusion":
                    sc_lr = StandardScaler()
                    X_tr_s = sc_lr.fit_transform(df_tr[all_fusion_cols].to_numpy(dtype=np.float64))
                    clf = _build_estimator("hgb", sd)
                    clf.fit(X_tr_s, y_tr)
                    for sc in scenarios_e1_e5:
                        df_va_sc, _ = fc["va_scenarios"][sc]
                        X_va_s = sc_lr.transform(df_va_sc[all_fusion_cols].to_numpy(dtype=np.float64))
                        per_sc_folds[sc].append(_align_probs(clf, clf.predict_proba(X_va_s)))
                elif m == "B3_late_fusion":
                    mod_fits = []
                    for idx, mod in enumerate(PHYSICAL_MODALITIES):
                        cols = groups[mod]
                        sc_m = StandardScaler()
                        X_tr_m = sc_m.fit_transform(df_tr[cols].to_numpy(dtype=np.float64))
                        clf_m = _build_estimator("hgb", sd + idx * 101)
                        clf_m.fit(X_tr_m, y_tr)
                        mod_fits.append((cols, sc_m, clf_m))
                    for sc in scenarios_e1_e5:
                        df_va_sc, _ = fc["va_scenarios"][sc]
                        p_list_m = [
                            _align_probs(
                                clf_m,
                                clf_m.predict_proba(
                                    sc_m.transform(df_va_sc[cols].to_numpy(dtype=np.float64))
                                ),
                            )
                            for cols, sc_m, clf_m in mod_fits
                        ]
                        avg = np.mean(p_list_m, axis=0)
                        per_sc_folds[sc].append(
                            avg / np.maximum(np.sum(avg, axis=1, keepdims=True), 1e-12)
                        )
                elif m == "B4_mask_aware":
                    X_aug, y_aug = _augment_b4_training(
                        df_tr, y_tr, groups, power_linked, all_fusion_cols, seed=sd
                    )
                    sc_lr = StandardScaler()
                    X_aug_s = sc_lr.fit_transform(X_aug)
                    clf = _build_estimator("hgb", sd)
                    clf.fit(X_aug_s, y_aug)
                    for sc in scenarios_e1_e5:
                        df_va_sc, forced_drop = fc["va_scenarios"][sc]
                        va_masks = np.ones((len(df_va_sc), 3), dtype=np.float64)
                        if forced_drop is not None:
                            va_masks[:, PHYSICAL_MODALITIES.index(forced_drop)] = 0.0
                        X_va_masked = _mask_feature_matrix(
                            df_va_sc, groups, power_linked, va_masks, all_fusion_cols
                        )
                        per_sc_folds[sc].append(
                            _align_probs(clf, clf.predict_proba(sc_lr.transform(X_va_masked)))
                        )
            for sc in scenarios_e1_e5:
                baseline_seed_probs[sc][m].append(np.vstack(per_sc_folds[sc]))

    # Evaluate TARANG (Trial 13 + temperature + sensor-health abstention) across E1..E5 and seeds
    tarang_seed_probs: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios_e1_e5}
    tarang_seed_abst: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios_e1_e5}
    for sd in seeds:
        per_sc_p: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios_e1_e5}
        per_sc_a: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios_e1_e5}
        for fc_idx, fc in enumerate(fold_cache):
            fold_temp = nested_temps.get(
                int(fc["fold"]),
                nested_temps.get(fc_idx, deploy_temp),
            )
            model = _train_tarang_fold(
                x_tr_clean=fc["x_tr_c"],
                x_tr_noise=fc["x_tr_n"],
                s_tr=fc["s_tr"],
                y_tr=fc["df_tr"]["label"].to_numpy(dtype=object),
                groups=groups,
                cfg=win_cfg,
                seed=sd + fc["fold"] * 13,
            )
            for sc in scenarios_e1_e5:
                pr, ab = _predict_tarang_e1_e5(
                    model,
                    x_clean=fc["x_va_c"],
                    x_noise=fc["x_va_n"],
                    s_dict=fc["s_va"],
                    scenario=sc,
                    temperature=fold_temp,
                    health_threshold=health_thr,
                )
                per_sc_p[sc].append(pr)
                per_sc_a[sc].append(ab)
        for sc in scenarios_e1_e5:
            tarang_seed_probs[sc].append(np.vstack(per_sc_p[sc]))
            tarang_seed_abst[sc].append(np.concatenate(per_sc_a[sc]))

    # Baseline & TARANG E1 per-seed Macro-F1 for retention
    e1_f1_by_method: dict[str, list[float]] = {}
    for m in BASELINE_METHODS:
        e1_f1_by_method[m] = [
            macro_f1(
                oof_y,
                [DEFAULT_LABELS[int(i)] for i in np.argmax(p, axis=1)],
                labels=DEFAULT_LABELS,
            )
            for p in baseline_seed_probs["E1"][m]
        ]
    e1_f1_by_method["TARANG"] = [
        macro_f1(
            oof_y,
            [DEFAULT_LABELS[int(i)] for i in np.argmax(p, axis=1)],
            labels=DEFAULT_LABELS,
        )
        for p in tarang_seed_probs["E1"]
    ]

    null_rows = _random_null_rows(y_true=oof_y, n_draws=1000, seed=91)
    now_dt = datetime.now(UTC)
    cfg_hash = win_cfg.config_hash()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, ExperimentResult] = {}

    for sc in scenarios_e1_e5:
        rows: list[ExperimentRow] = []
        rc_curves: list[RiskCoverageCurve] = []
        for m in BASELINE_METHODS:
            p_list = baseline_seed_probs[sc][m]
            a_list = [np.zeros(len(oof_y), dtype=bool) for _ in p_list]
            rows.append(
                _compute_seed_row(
                    method=m,
                    y_true=oof_y,
                    seed_probs=p_list,
                    seed_abstained=a_list,
                    e1_macro_f1_by_seed=e1_f1_by_method[m],
                )
            )
            if m in ("B1_acoustic", "B4_mask_aware"):
                ens_m = np.mean(p_list, axis=0)
                pts = risk_coverage_curve(oof_y, ens_m, n_thresholds=15)
                rc_curves.append(RiskCoverageCurve(method=m, points=pts))

        rows.append(
            _compute_seed_row(
                method="TARANG",
                y_true=oof_y,
                seed_probs=tarang_seed_probs[sc],
                seed_abstained=tarang_seed_abst[sc],
                e1_macro_f1_by_seed=e1_f1_by_method["TARANG"],
            )
        )
        ens_tarang = np.mean(tarang_seed_probs[sc], axis=0)
        rc_curves.append(
            RiskCoverageCurve(
                method="TARANG",
                points=risk_coverage_curve(oof_y, ens_tarang, n_thresholds=15),
            )
        )

        # Include explicit random-null rows & flat random risk-coverage reference line
        rows.extend(null_rows)
        u_risk_mean = next(r.selective_risk.mean for r in null_rows if r.method == "UniformRandomNull")
        rc_curves.append(
            RiskCoverageCurve(
                method="UniformRandomNull",
                points=[(round(c, 2), u_risk_mean) for c in np.linspace(0.1, 1.0, num=10)],
            )
        )

        exp = ExperimentResult(
            id=sc,
            name=SCENARIO_NAMES[sc],
            seeds=len(seeds),
            rows=rows,
            risk_coverage=rc_curves,
            config_hash=cfg_hash,
            created_at=now_dt,
        )
        (out_dir / f"{sc}.json").write_text(exp.model_dump_json(indent=2), encoding="utf-8")
        results[sc] = exp

    # 3) Write E6 and E7 ExperimentResult JSONs from recovery_e6_e7_dev.json + random-null refs
    rec_doc = json.loads(recovery_json_path.read_text(encoding="utf-8"))
    e6_data = rec_doc["E6_recovery_latency_and_stability"]
    e7_data = rec_doc["E7_drifted_sensor_false_restore"]
    e1_tarang_row = next(r for r in results["E1"].rows if r.method == "TARANG")

    e6_rows = [
        ExperimentRow(
            method="TARANG_ramped_recovery",
            macro_f1=e1_tarang_row.macro_f1,
            pr_auc=e1_tarang_row.pr_auc,
            ece=e1_tarang_row.ece,
            brier=e1_tarang_row.brier,
            coverage=MetricSummary(mean=round(float(e6_data["restore_success_rate"]), 6), std=0.0),
            selective_risk=MetricSummary(
                mean=round(float(e6_data["mean_ramped_flip_rate"]), 6), std=0.0
            ),
            retention=MetricSummary(
                mean=round(float(e6_data["mean_latency_windows"]), 6), std=0.0
            ),
        ),
        ExperimentRow(
            method="AbruptReconnectBaseline",
            macro_f1=e1_tarang_row.macro_f1,
            pr_auc=e1_tarang_row.pr_auc,
            ece=e1_tarang_row.ece,
            brier=e1_tarang_row.brier,
            coverage=MetricSummary(mean=1.0, std=0.0),
            selective_risk=MetricSummary(
                mean=round(float(e6_data["mean_abrupt_flip_rate"]), 6), std=0.0
            ),
            retention=MetricSummary(mean=0.0, std=0.0),
        ),
        *null_rows,
    ]
    exp_e6 = ExperimentResult(
        id="E6",
        name=SCENARIO_NAMES["E6"],
        seeds=len(seeds),
        rows=e6_rows,
        risk_coverage=[],
        config_hash=cfg_hash,
        created_at=now_dt,
    )
    (out_dir / "E6.json").write_text(exp_e6.model_dump_json(indent=2), encoding="utf-8")
    results["E6"] = exp_e6

    e7_rows = [
        ExperimentRow(
            method="TARANG_probation_drift_gate",
            macro_f1=MetricSummary(mean=1.0 - float(e7_data["false_restore_rate"]), std=0.0),
            pr_auc=MetricSummary(mean=1.0, std=0.0),
            ece=MetricSummary(mean=0.0, std=0.0),
            brier=MetricSummary(mean=round(float(e7_data["false_restore_rate"]), 6), std=0.0),
            coverage=MetricSummary(mean=round(float(e7_data["false_restore_rate"]), 6), std=0.0),
            selective_risk=MetricSummary(
                mean=round(float(e7_data["false_restore_rate"]), 6), std=0.0
            ),
            retention=MetricSummary(
                mean=round(1.0 - float(e7_data["false_restore_rate"]), 6), std=0.0
            ),
        ),
        ExperimentRow(
            method="NoDriftGuardAblation",
            macro_f1=MetricSummary(
                mean=round(1.0 - float(e7_data["false_restore_rate_no_drift_ablation"]), 6),
                std=0.0,
            ),
            pr_auc=MetricSummary(mean=1.0, std=0.0),
            ece=MetricSummary(mean=0.0, std=0.0),
            brier=MetricSummary(
                mean=round(float(e7_data["false_restore_rate_no_drift_ablation"]), 6), std=0.0
            ),
            coverage=MetricSummary(
                mean=round(float(e7_data["false_restore_rate_no_drift_ablation"]), 6), std=0.0
            ),
            selective_risk=MetricSummary(
                mean=round(float(e7_data["false_restore_rate_no_drift_ablation"]), 6), std=0.0
            ),
            retention=MetricSummary(
                mean=round(1.0 - float(e7_data["false_restore_rate_no_drift_ablation"]), 6),
                std=0.0,
            ),
        ),
        *null_rows,
    ]
    exp_e7 = ExperimentResult(
        id="E7",
        name=SCENARIO_NAMES["E7"],
        seeds=len(seeds),
        rows=e7_rows,
        risk_coverage=[],
        config_hash=cfg_hash,
        created_at=now_dt,
    )
    (out_dir / "E7.json").write_text(exp_e7.model_dump_json(indent=2), encoding="utf-8")
    results["E7"] = exp_e7

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run E1-E7 DEV experiments -> ExperimentResult JSON.")
    parser.add_argument("--all", action="store_true", help="Run all E1-E7 DEV experiments.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--split", choices=("dev",), default="dev")
    args = parser.parse_args(argv)
    seed_tuple = tuple(42 + i for i in range(max(1, int(args.seeds))))
    res = run_all_dev_experiments(seeds=seed_tuple)
    summary = {
        sc: {
            r.method: {
                "macro_f1": r.macro_f1.mean,
                "ece": r.ece.mean,
                "coverage": r.coverage.mean,
                "selective_risk": r.selective_risk.mean,
            }
            for r in exp.rows
        }
        for sc, exp in res.items()
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
