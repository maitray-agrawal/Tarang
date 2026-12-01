"""Train & evaluate Signal DNA strictly on DEV runs (TRAIN fit -> VAL fold eval)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.ingestion.loaders import (  # noqa: E402
    load_mtc_df,
    load_wav_window,
    resolve_run_files,
    stream_acc_windows,
)
from app.schemas import FailureType  # noqa: E402
from app.sensor_intelligence.signal_dna import (  # noqa: E402
    SIGNAL_DNA_CLASSES,
    SIGNAL_DNA_FEATURE_NAMES,
    ModalityReferenceStats,
    SignalDNAModel,
    extract_signal_dna_features,
)
from ml.fault_injector import corrupt_1d_array, corrupt_power_mtc_window  # noqa: E402

FAULT_TYPES: tuple[FailureType, ...] = (
    FailureType.DROPOUT,
    FailureType.INTERMITTENT,
    FailureType.NOISE,
    FailureType.DRIFT,
    FailureType.SATURATION,
    FailureType.FLATLINE,
    FailureType.STALE,
)
TRAIN_SEVERITIES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
CURVE_SEVERITIES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _downsample_stride(arr: np.ndarray, target_len: int = 1024) -> np.ndarray:
    """Keep high-resolution waveform segment cleanly capped at `target_len` samples."""
    if arr.size <= target_len:
        return np.asarray(arr, dtype=np.float64)
    step = max(1, arr.size // target_len)
    return np.asarray(arr[::step][:target_len], dtype=np.float64)


def load_dev_raw_windows(
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    data_dir: Path = REPO_ROOT / "data" / "processed",
    config: str = "imi_vm20i",
    max_windows_per_run: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Load clean DEV raw window slices strictly for runs in `fold_population_run_ids`."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    feat_df = pd.read_parquet(data_dir / f"features_{config}.parquet")
    dev_pool = set(splits["fold_population_run_ids"])
    dev_df = feat_df[feat_df["split"].isin(["train", "val"])].copy()

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rid, grp in dev_df.groupby("run_id", sort=True):
        run_id = str(rid)
        if run_id not in dev_pool:
            raise ValueError(f"Non-DEV run encountered: {run_id!r}")
        grp = grp.sort_values("t_start_s").reset_index(drop=True)
        # Prioritize keeping natural MTConnect gap windows plus evenly spaced coverage
        gap_idx = set(grp.index[grp["pwr_sample_count"] == 0].tolist())
        step = max(1, len(grp) // max_windows_per_run)
        uniform_idx = set(range(0, len(grp), step))
        chosen_idx = sorted((uniform_idx | gap_idx))[: max_windows_per_run + len(gap_idx)]
        sub = grp.iloc[chosen_idx]

        rdir = raw_root / config / run_id
        files = resolve_run_files(rdir)
        bounds = [(float(r.t_start_s), float(r.t_end_s)) for r in sub.itertuples()]
        vib_slices = stream_acc_windows(files["acc"], bounds)
        s0_path = next((p for p in files["wavs"] if "_s0" in p.name), files["wavs"][0])
        mtc_df = load_mtc_df(files["mtc"])

        for pos, row in enumerate(sub.itertuples()):
            t0, t1 = float(row.t_start_s), float(row.t_end_s)
            vib_1d = _downsample_stride(vib_slices[pos][:, 0], target_len=1024)
            aco_arr, _ = load_wav_window(s0_path, t0, t1)
            aco_1d = _downsample_stride(aco_arr, target_len=1024)

            mtc_sub = mtc_df[(mtc_df["time"] >= t0) & (mtc_df["time"] <= t1)]
            direct_w = pd.to_numeric(mtc_sub["watt"], errors="coerce").dropna()
            nat_gap = len(direct_w) == 0
            if not direct_w.empty:
                pwr_arr = direct_w.to_numpy(dtype=np.float64)
            else:
                prior = pd.to_numeric(
                    mtc_df.loc[mtc_df["time"] < t0, "watt"], errors="coerce"
                ).dropna()
                hold = float(prior.iloc[-1]) if not prior.empty else 1800.0
                pwr_arr = np.full(4, hold, dtype=np.float64)

            by_run[run_id].append(
                {
                    "run_id": run_id,
                    "window_id": str(row.window_id),
                    "split": str(row.split),
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "mtc_df": mtc_df,
                    "signals": {
                        "vibration": vib_1d,
                        "acoustic": aco_1d,
                        "power": pwr_arr,
                    },
                    "natural_mtc_gap": bool(nat_gap),
                }
            )
    return dict(by_run)


def load_dev_32pt_signal_store_windows(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    config: str = "imi_vm20i",
) -> dict[str, list[dict[str, Any]]]:
    """Load DEV-only 32-pt UI signal_store windows for replay-domain Signal DNA training."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    dev_pool = set(splits["fold_population_run_ids"])
    sig_df = pd.read_parquet(data_dir / f"signal_store_{config}.parquet")
    dev_df = sig_df[sig_df["split"].isin(["train", "val"])].copy()

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rid, grp in dev_df.groupby("run_id", sort=True):
        run_id = str(rid)
        if run_id not in dev_pool:
            raise ValueError(f"Non-DEV run encountered: {run_id!r}")
        for row in grp.sort_values(["seq", "t_start_s"]).itertuples():
            by_run[run_id].append(
                {
                    "run_id": run_id,
                    "window_id": str(row.window_id),
                    "split": str(row.split),
                    "t_start_s": float(row.t_start_s),
                    "t_end_s": float(row.t_end_s),
                    "mtc_df": None,
                    "signals": {
                        "vibration": np.asarray(json.loads(row.vibration_json), dtype=np.float64),
                        "acoustic": np.asarray(json.loads(row.acoustic_json), dtype=np.float64),
                        "power": np.asarray(json.loads(row.power_json), dtype=np.float64),
                    },
                    "natural_mtc_gap": bool(row.natural_mtc_gap),
                }
            )
    return dict(by_run)


def _vectorize(feats: dict[str, float]) -> np.ndarray:
    return np.array([float(feats[k]) for k in SIGNAL_DNA_FEATURE_NAMES], dtype=np.float64)


def _build_reference_stats(
    run_windows: dict[str, list[dict[str, Any]]], train_runs: set[str]
) -> dict[str, ModalityReferenceStats]:
    """Fit healthy reference stats strictly on clean windows from `train_runs`."""
    buckets: dict[str, list[np.ndarray]] = {"vibration": [], "acoustic": [], "power": []}
    for rid in sorted(train_runs):
        for w in run_windows.get(rid, []):
            for mod in ("vibration", "acoustic", "power"):
                buckets[mod].append(w["signals"][mod])
    return {mod: ModalityReferenceStats.fit_from_arrays(arrs) for mod, arrs in buckets.items()}


def _build_examples(
    run_windows: dict[str, list[dict[str, Any]]],
    target_runs: set[str],
    ref_stats: dict[str, ModalityReferenceStats],
    *,
    severities: tuple[float, ...],
    seed: int,
) -> tuple[np.ndarray, list[str], np.ndarray, list[dict[str, Any]]]:
    """Build clean + raw-injected Signal DNA feature matrix for `target_runs`."""
    rng = np.random.default_rng(seed)
    Xs: list[np.ndarray] = []
    ys: list[str] = []
    rels: list[float] = []
    metas: list[dict[str, Any]] = []

    for rid in sorted(target_runs):
        for w in run_windows.get(rid, []):
            nat_gap = bool(w["natural_mtc_gap"])
            t0, t1 = float(w["t_start_s"]), float(w["t_end_s"])
            mtc_df = w.get("mtc_df")
            for mod in ("vibration", "acoustic", "power"):
                clean_sig = w["signals"][mod]
                is_gap_pwr = bool(mod == "power" and nat_gap)
                clean_meta = {
                    "natural_mtc_gap": is_gap_pwr,
                    "is_injected_fault": False,
                    "injected_missing_ratio": 0.0,
                }
                feats_clean = extract_signal_dna_features(
                    clean_sig, ref_stats=ref_stats[mod], meta=clean_meta
                )
                Xs.append(_vectorize(feats_clean))
                ys.append(FailureType.NONE.value)
                rels.append(0.95 if not is_gap_pwr else 0.92)
                metas.append(
                    {
                        "run_id": rid,
                        "modality": mod,
                        "severity": 0.0,
                        "natural_mtc_gap": is_gap_pwr,
                        "is_injected_fault": False,
                    }
                )

                for f_type in FAULT_TYPES:
                    for sev in severities:
                        if mod == "power" and mtc_df is not None:
                            corr_df, p_meta = corrupt_power_mtc_window(
                                mtc_df, t0, t1, fault_type=f_type, severity=sev, rng=rng
                            )
                            sub = corr_df[(corr_df["time"] >= t0) & (corr_df["time"] <= t1)]
                            sig_corr = (
                                sub["watt"].to_numpy(dtype=np.float64)
                                if not sub.empty
                                else np.empty(0)
                            )
                            inj_meta = {
                                "natural_mtc_gap": nat_gap,
                                "is_injected_fault": True,
                                "injected_missing_ratio": p_meta["injected_missing_ratio"],
                            }
                        else:
                            rail = 0.99 * (1.0 - 0.5 * sev) if (
                                mod == "acoustic" and f_type == FailureType.SATURATION
                            ) else None
                            sig_corr, miss_r = corrupt_1d_array(
                                clean_sig, fault_type=f_type, severity=sev, rng=rng, rail_abs=rail
                            )
                            inj_meta = {
                                "natural_mtc_gap": False,
                                "is_injected_fault": True,
                                "injected_missing_ratio": miss_r,
                            }

                        feats_inj = extract_signal_dna_features(
                            sig_corr, ref_stats=ref_stats[mod], meta=inj_meta
                        )
                        Xs.append(_vectorize(feats_inj))
                        ys.append(f_type.value)
                        target_rel = 0.0 if f_type == FailureType.DROPOUT else max(
                            0.02, 1.0 - 0.92 * sev
                        )
                        rels.append(target_rel)
                        metas.append(
                            {
                                "run_id": rid,
                                "modality": mod,
                                "severity": sev,
                                "natural_mtc_gap": is_gap_pwr,
                                "is_injected_fault": True,
                            }
                        )

    return np.vstack(Xs), ys, np.asarray(rels, dtype=np.float64), metas


def train_and_evaluate_signal_dna(
    *,
    run_windows: dict[str, list[dict[str, Any]]],
    splits: dict[str, Any],
    report_path: Path = REPO_ROOT / "artifacts" / "signal_dna_report.json",
    model_path: Path = REPO_ROOT / "artifacts" / "models" / "signal_dna.joblib",
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-validate on DEV group folds, confirm natural gaps safe, fit final TRAIN model."""
    folds = splits["group_k_folds"]
    oof_true: list[str] = []
    oof_pred: list[str] = []
    oof_rel: list[float] = []
    oof_meta: list[dict[str, Any]] = []

    for fold in folds:
        tr_runs = set(fold["train_runs"])
        va_runs = set(fold["val_runs"])
        active_va = va_runs & set(run_windows.keys())
        if not active_va:
            continue

        ref_fold = _build_reference_stats(run_windows, tr_runs)
        X_tr, y_tr, rel_tr, _ = _build_examples(
            run_windows,
            tr_runs,
            ref_fold,
            severities=TRAIN_SEVERITIES,
            seed=seed + int(fold["fold"]),
        )
        X_va, y_va, _, meta_va = _build_examples(
            run_windows,
            active_va,
            ref_fold,
            severities=CURVE_SEVERITIES[1:],
            seed=seed + 100 + int(fold["fold"]),
        )
        fold_model = SignalDNAModel.fit(
            X=X_tr,
            y_fault_type=y_tr,
            y_reliability=rel_tr,
            ref_stats_by_mod=ref_fold,
            seed=seed,
        )
        probs = fold_model.clf.predict_proba(X_va)
        preds = [str(x) for x in fold_model.clf.predict(X_va)]
        cls_list = [str(c) for c in fold_model.clf.classes_]
        p_none_idx = cls_list.index(FailureType.NONE.value)
        p_none = probs[:, p_none_idx]
        reg_rel = np.clip(fold_model.reg.predict(X_va), 0.0, 1.0)
        rel_pred = np.clip(0.5 * reg_rel + 0.5 * p_none, 0.0, 1.0)

        for idx, m in enumerate(meta_va):
            # Enforce natural MTConnect gap immunity parity with SignalDNAModel.predict_one
            if (
                m["modality"] == "power"
                and m["natural_mtc_gap"]
                and not m["is_injected_fault"]
            ):
                preds[idx] = FailureType.NONE.value
                rel_pred[idx] = 0.92
            elif preds[idx] == FailureType.DROPOUT.value:
                rel_pred[idx] = 0.0

        oof_true.extend(y_va)
        oof_pred.extend(preds)
        oof_rel.extend([float(r) for r in rel_pred])
        oof_meta.extend(meta_va)

    prec, rec, f1, sup = precision_recall_fscore_support(
        oof_true, oof_pred, labels=list(SIGNAL_DNA_CLASSES), zero_division=0
    )
    per_fault: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(SIGNAL_DNA_CLASSES):
        per_fault[cls_name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    # Reliability vs severity curve
    rel_curve: list[dict[str, Any]] = []
    for sev in CURVE_SEVERITIES:
        vals = [
            oof_rel[i]
            for i, m in enumerate(oof_meta)
            if abs(float(m["severity"]) - sev) < 1e-6
        ]
        rel_curve.append(
            {
                "severity": float(sev),
                "mean_reliability": round(float(np.mean(vals)), 4) if vals else 0.0,
                "std_reliability": round(float(np.std(vals)), 4) if vals else 0.0,
                "count": len(vals),
            }
        )

    # Confirm natural MTConnect gaps (clean power windows with natural_mtc_gap=True) are NOT faults
    nat_gap_indices = [
        i
        for i, m in enumerate(oof_meta)
        if m["modality"] == "power" and m["natural_mtc_gap"] and not m["is_injected_fault"]
    ]
    nat_gap_flagged = [
        oof_pred[i] for i in nat_gap_indices if oof_pred[i] != FailureType.NONE.value
    ]

    # Fit final deployable SignalDNAModel strictly on outer TRAIN runs only (never val/test!)
    outer_train_runs = {e["run_id"] for e in splits["splits"]["train"]} & set(run_windows.keys())
    final_ref = _build_reference_stats(run_windows, outer_train_runs)
    X_fin, y_fin, rel_fin, _ = _build_examples(
        run_windows, outer_train_runs, final_ref, severities=TRAIN_SEVERITIES, seed=seed
    )
    final_model = SignalDNAModel.fit(
        X=X_fin,
        y_fault_type=y_fin,
        y_reliability=rel_fin,
        ref_stats_by_mod=final_ref,
        seed=seed,
    )
    final_model.save(model_path)

    try:
        rel_model_path = model_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_model_path = str(model_path)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "evaluation_pool": "DEV_5_group_folds_only",
        "final_model_fit_runs": sorted(outer_train_runs),
        "model_path": rel_model_path,
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_fault_metrics": per_fault,
        "reliability_vs_severity": rel_curve,
        "natural_mtc_gap_check": {
            "natural_gap_windows_evaluated": len(nat_gap_indices),
            "flagged_as_fault_count": len(nat_gap_flagged),
            "false_positive_rate": round(
                len(nat_gap_flagged) / max(1, len(nat_gap_indices)), 6
            ),
            "confirmed_not_flagged": len(nat_gap_flagged) == 0,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate Signal DNA on DEV runs only")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "data" / "raw" / "msm")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--config", default="imi_vm20i")
    parser.add_argument("--domain", choices=("raw", "replay_32pt"), default="raw")
    parser.add_argument(
        "--report-path", type=Path, default=REPO_ROOT / "artifacts" / "signal_dna_report.json"
    )
    parser.add_argument(
        "--model-path", type=Path, default=REPO_ROOT / "artifacts" / "models" / "signal_dna.joblib"
    )
    parser.add_argument("--max-windows-per-run", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    splits = json.loads((args.data_dir / "splits.json").read_text(encoding="utf-8"))
    if args.domain == "replay_32pt":
        run_windows = load_dev_32pt_signal_store_windows(
            data_dir=args.data_dir,
            config=args.config,
        )
    else:
        run_windows = load_dev_raw_windows(
            raw_root=args.raw_root,
            data_dir=args.data_dir,
            config=args.config,
            max_windows_per_run=args.max_windows_per_run,
        )
    rep = train_and_evaluate_signal_dna(
        run_windows=run_windows,
        splits=splits,
        report_path=args.report_path,
        model_path=args.model_path,
        seed=args.seed,
    )
    rep["signal_domain"] = args.domain
    rep["model_size_bytes"] = args.model_path.stat().st_size
    args.report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
