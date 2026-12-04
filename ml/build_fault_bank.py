"""Build offline precomputed demo FAULT BANK from real raw MSM signals (DEMO runs only)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.ingestion.loaders import (
    load_mtc_df,
    load_wav_window,
    resolve_run_files,
    stream_acc_windows,
)
from app.preprocessing.features import (
    extract_acoustic_features,
    extract_mtconnect_context_features,
    extract_power_features,
    extract_vibration_features,
)
from app.preprocessing.signal_store import _downsample_1d, _sample_mtc_trace
from app.schemas import FailureType, FaultSpec, Modality
from app.sensor_intelligence.signal_dna import (
    POWER_SIGNAL_DNA_FEATURE_NAMES,
    SIGNAL_DNA_FEATURE_NAMES,
    SignalDNAModel,
)

from ml.fault_injector import (
    _apply_power_linked_drop,
    _load_power_linked_cols,
    _window_rng,
    corrupt_1d_array,
    corrupt_power_mtc_window,
)

DEMO_RUNS: tuple[str, ...] = ("dataset16", "dataset17", "dataset3")
EXCLUDED_TEST_RUNS: frozenset[str] = frozenset(json.loads((BACKEND_DIR / "demo_data" / "demo_manifest.json").read_text(encoding="utf-8"))["excluded_test_runs"])
SEVERITIES: tuple[float, ...] = (0.5, 1.0)


@dataclass(frozen=True)
class FaultPreset:
    """Named fault bank preset mapped cleanly to (modality, FailureType)."""

    name: str
    modality: Modality
    fault_type: FailureType


# Order matches decision priority: noise_acoustic FIRST as headline storyline fault.
FAULT_PRESETS: tuple[FaultPreset, ...] = (
    FaultPreset("noise_acoustic", Modality.ACOUSTIC, FailureType.NOISE),
    FaultPreset("drop_vibration", Modality.VIBRATION, FailureType.DROPOUT),
    FaultPreset("drop_acoustic", Modality.ACOUSTIC, FailureType.DROPOUT),
    FaultPreset("drop_power", Modality.POWER, FailureType.DROPOUT),
    FaultPreset("drift_vibration", Modality.VIBRATION, FailureType.DRIFT),
    FaultPreset("saturation_vibration", Modality.VIBRATION, FailureType.SATURATION),
    FaultPreset("intermittent_power", Modality.POWER, FailureType.INTERMITTENT),
    FaultPreset("stale_power", Modality.POWER, FailureType.STALE),
)


def _model_feature_columns(feature_groups: dict[str, Any]) -> list[str]:
    col_to_group: dict[str, str] = feature_groups["column_to_group"]
    model_groups = {"vibration", "acoustic", "power", "context"}
    return [col for col, grp in col_to_group.items() if grp in model_groups]


def _power_meta_from_corr(
    *,
    corr_mtc: pd.DataFrame,
    t0: float,
    t1: float,
    fault_type: FailureType,
    severity: float,
    pwr_meta: dict[str, Any],
    pwr_feats: dict[str, float],
) -> dict[str, Any]:
    sub = corr_mtc[(corr_mtc["time"] >= t0) & (corr_mtc["time"] <= t1)]
    valid_mask = pd.to_numeric(sub["watt"], errors="coerce").notna()
    sample_times = sub.loc[valid_mask, "time"].to_numpy(dtype=np.float64)
    sev = float(np.clip(severity, 0.0, 1.0))

    meta: dict[str, Any] = {
        "natural_mtc_gap": bool(pwr_meta.get("natural_mtc_gap", False)),
        "is_injected_fault": fault_type != FailureType.NONE,
        "injected_missing_ratio": float(pwr_meta.get("injected_missing_ratio", 0.0)),
        "t_start_s": float(t0),
        "t_end_s": float(t1),
        "sample_times": sample_times,
        "pwr_sample_count": float(pwr_feats.get("pwr_sample_count", float(sample_times.size))),
        "pwr_gap_ratio": float(pwr_feats.get("pwr_gap_ratio", 0.0)),
    }
    if fault_type == FailureType.DROPOUT:
        meta["pwr_sample_count"] = 0.0
        meta["pwr_gap_ratio"] = 1.0
        meta["pwr_time_since_last_sample_s"] = 5.0
        meta["pwr_sample_jitter_s"] = 0.0
    elif fault_type == FailureType.STALE:
        # Enforce monotone degradation between sev=0.5 and sev=1.0 even when polls drop at >=0.45.
        meta["pwr_sample_count"] = 0.0
        meta["pwr_gap_ratio"] = 1.0
        meta["pwr_time_since_last_sample_s"] = round(0.55 + 2.0 * sev, 4)
        meta["pwr_sample_jitter_s"] = 0.0
    elif fault_type == FailureType.INTERMITTENT:
        meta["pwr_time_since_last_sample_s"] = round(0.15 + 0.65 * sev, 4)
        meta["pwr_sample_jitter_s"] = round(0.08 + 0.25 * sev, 4)
    return meta


def build_fault_bank(
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    demo_dir: Path = BACKEND_DIR / "demo_data",
    model_path: Path = BACKEND_DIR / "model_store" / "signal_dna.joblib",
    out_path: Path = BACKEND_DIR / "demo_data" / "fault_bank.parquet",
    report_path: Path = REPO_ROOT / "ml" / "results" / "fault_bank_report.json",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate offline FAULT BANK from real raw MSM waveforms strictly on DEMO runs."""
    t_wall0 = time.perf_counter()
    feat_df = pd.read_parquet(demo_dir / "features_imi_vm20i.parquet")
    sig_df = pd.read_parquet(demo_dir / "signal_store_imi_vm20i.parquet")
    feature_groups = json.loads((demo_dir / "feature_groups.json").read_text(encoding="utf-8"))
    model_cols = _model_feature_columns(feature_groups)
    assert len(model_cols) == 147, f"Expected 147 model features, got {len(model_cols)}"
    power_linked_cols = _load_power_linked_cols(model_cols)

    observed_runs = set(feat_df["run_id"].astype(str))
    if observed_runs & EXCLUDED_TEST_RUNS or not observed_runs.issubset(DEMO_RUNS):
        raise ValueError(f"Demo data contains non-demo runs: {sorted(observed_runs)}")

    dna_model = SignalDNAModel.load(model_path)

    merged = feat_df.merge(
        sig_df[
            [
                "window_id",
                "seq",
                "natural_mtc_gap",
                "vibration_json",
                "acoustic_json",
                "power_json",
                "mtconnect_json",
            ]
        ],
        on="window_id",
        how="inner",
    ).sort_values(["run_id", "seq"]).reset_index(drop=True)

    # Preload raw DEMO signals into memory once (strictly DEMO_RUNS only).
    raw_cache: dict[str, dict[str, Any]] = {}
    for run_id in DEMO_RUNS:
        if run_id in EXCLUDED_TEST_RUNS:
            raise ValueError(f"Refusing forbidden run {run_id}")
        sub = merged[merged["run_id"] == run_id].sort_values("seq")
        rdir = raw_root / "imi_vm20i" / run_id
        files = resolve_run_files(rdir)
        bounds = [(float(r.t_start_s), float(r.t_end_s)) for r in sub.itertuples()]
        vib_slices = stream_acc_windows(files["acc"], bounds)
        mtc_df = load_mtc_df(files["mtc"])
        wav_arrays: list[dict[str, tuple[np.ndarray, float]]] = []
        for t0, t1 in bounds:
            wdict: dict[str, tuple[np.ndarray, float]] = {}
            for wp in files["wavs"]:
                ch_tag = "s0" if "_s0" in wp.name else "s1" if "_s1" in wp.name else "s2"
                arr, sr = load_wav_window(wp, t0, t1)
                wdict[ch_tag] = (arr, float(sr))
            wav_arrays.append(wdict)
        raw_cache[run_id] = {
            "vib_slices": vib_slices,
            "mtc_df": mtc_df,
            "wav_arrays": wav_arrays,
        }

    # Evaluate clean baseline Signal DNA outputs once across all 181 demo windows.
    clean_dna_inputs: dict[str, list[tuple[str, np.ndarray, dict[str, Any]]]] = {
        "vibration": [],
        "acoustic": [],
        "power": [],
    }
    clean_base_rows: list[dict[str, Any]] = []
    for run_id in DEMO_RUNS:
        sub = merged[merged["run_id"] == run_id].sort_values("seq")
        rc = raw_cache[run_id]
        mtc_df = rc["mtc_df"]
        for pos, row in enumerate(sub.itertuples()):
            t0, t1 = float(row.t_start_s), float(row.t_end_s)
            nat_gap = bool(row.natural_mtc_gap)
            vib_sig = np.asarray(json.loads(row.vibration_json), dtype=np.float64)
            aco_sig = np.asarray(json.loads(row.acoustic_json), dtype=np.float64)
            pwr_sig = np.asarray(json.loads(row.power_json), dtype=np.float64)
            mtc_sub = mtc_df[(mtc_df["time"] >= t0) & (mtc_df["time"] <= t1)]
            valid_mask = pd.to_numeric(mtc_sub["watt"], errors="coerce").notna()
            sample_times = mtc_sub.loc[valid_mask, "time"].to_numpy(dtype=np.float64)

            clean_dna_inputs["vibration"].append(
                ("vibration", vib_sig, {"natural_mtc_gap": False, "is_injected_fault": False})
            )
            clean_dna_inputs["acoustic"].append(
                ("acoustic", aco_sig, {"natural_mtc_gap": False, "is_injected_fault": False})
            )
            clean_dna_inputs["power"].append(
                (
                    "power",
                    np.empty(0, dtype=np.float64) if nat_gap else pwr_sig,
                    {
                        "natural_mtc_gap": nat_gap,
                        "is_injected_fault": False,
                        "injected_missing_ratio": 0.0,
                        "t_start_s": t0,
                        "t_end_s": t1,
                        "sample_times": sample_times,
                        "pwr_sample_count": float(row.pwr_sample_count),
                        "pwr_gap_ratio": float(row.pwr_gap_ratio),
                    },
                )
            )
            clean_base_rows.append(
                {
                    "row": row,
                    "pos": pos,
                    "run_id": run_id,
                    "sample_times": sample_times,
                }
            )

    clean_dna_res = {
        mod: dna_model.predict_batch(clean_dna_inputs[mod])
        for mod in ("vibration", "acoustic", "power")
    }
    clean_rel_by_wid: dict[str, dict[str, float]] = {}
    for idx, entry in enumerate(clean_base_rows):
        wid = str(entry["row"].window_id)
        clean_rel_by_wid[wid] = {
            mod: float(clean_dna_res[mod][idx]["reliability"])
            for mod in ("vibration", "acoustic", "power")
        }

    # Build precomputed fault bank across all 8 presets x 2 severities x 181 demo windows.
    bank_rows: list[dict[str, Any]] = []
    batch_dna_items: list[tuple[str, np.ndarray, dict[str, Any]]] = []
    batch_dna_targets: list[tuple[int, str]] = []

    for preset in FAULT_PRESETS:
        for severity in SEVERITIES:
            spec = FaultSpec(
                modality=preset.modality,
                type=preset.fault_type,
                severity=float(severity),
                start_s=0.0,
                duration_s=None,
                seed=seed,
            )
            for idx, entry in enumerate(clean_base_rows):
                row = entry["row"]
                run_id = entry["run_id"]
                pos = entry["pos"]
                wid = str(row.window_id)
                t0, t1 = float(row.t_start_s), float(row.t_end_s)
                nat_gap = bool(row.natural_mtc_gap)
                rc = raw_cache[run_id]
                rng = _window_rng(run_id, wid, spec)

                # Start from clean model features and clean 32-pt signals
                feats: dict[str, float] = {
                    col: float(getattr(row, col)) for col in model_cols
                }
                vib_json = str(row.vibration_json)
                aco_json = str(row.acoustic_json)
                pwr_json = str(row.power_json)
                mtc_json = str(row.mtconnect_json)

                has_vib = bool(row.has_vibration)
                has_aco = bool(row.has_acoustic)
                has_pwr = bool(row.has_power)
                missing_ratio = 0.0

                vib_sig_32 = np.asarray(json.loads(vib_json), dtype=np.float64)
                aco_sig_32 = np.asarray(json.loads(aco_json), dtype=np.float64)
                pwr_sig_32 = (
                    np.empty(0, dtype=np.float64)
                    if nat_gap
                    else np.asarray(json.loads(pwr_json), dtype=np.float64)
                )

                vib_meta_clean = {"natural_mtc_gap": False, "is_injected_fault": False}
                aco_meta_clean = {"natural_mtc_gap": False, "is_injected_fault": False}
                pwr_meta_clean = {
                    "natural_mtc_gap": nat_gap,
                    "is_injected_fault": False,
                    "injected_missing_ratio": 0.0,
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "sample_times": entry["sample_times"],
                    "pwr_sample_count": float(feats["pwr_sample_count"]),
                    "pwr_gap_ratio": float(feats["pwr_gap_ratio"]),
                }

                vib_meta = dict(vib_meta_clean)
                aco_meta = dict(aco_meta_clean)
                pwr_meta_eval = dict(pwr_meta_clean)

                if preset.modality == Modality.VIBRATION:
                    vib_work = rc["vib_slices"][pos].copy()
                    miss_list: list[float] = []
                    for ch in range(vib_work.shape[1]):
                        vib_work[:, ch], mr = corrupt_1d_array(
                            vib_work[:, ch],
                            fault_type=preset.fault_type,
                            severity=severity,
                            rng=rng,
                        )
                        miss_list.append(mr)
                    missing_ratio = float(np.mean(miss_list)) if miss_list else 1.0
                    feats.update(extract_vibration_features(vib_work, 51200.0))
                    has_vib = bool(preset.fault_type != FailureType.DROPOUT and missing_ratio < 0.99)
                    vib_trace = _downsample_1d(vib_work[:, 0], 32, mode="envelope")
                    vib_json = json.dumps(vib_trace)
                    vib_sig_32 = np.asarray(vib_trace, dtype=np.float64)
                    vib_meta = {
                        "natural_mtc_gap": False,
                        "is_injected_fault": True,
                        "injected_missing_ratio": missing_ratio,
                    }

                elif preset.modality == Modality.ACOUSTIC:
                    wav_corr: dict[str, np.ndarray] = {}
                    sr_val = 48000.0
                    miss_list = []
                    for ch_tag, (arr, sr) in rc["wav_arrays"][pos].items():
                        sr_val = sr
                        arr_c, mr = corrupt_1d_array(
                            arr,
                            fault_type=preset.fault_type,
                            severity=severity,
                            rng=rng,
                        )
                        wav_corr[ch_tag] = arr_c
                        miss_list.append(mr)
                    missing_ratio = float(np.mean(miss_list)) if miss_list else 1.0
                    feats.update(extract_acoustic_features(wav_corr, sr_val))
                    has_aco = bool(preset.fault_type != FailureType.DROPOUT and missing_ratio < 0.99)
                    s0_corr = wav_corr.get("s0", next(iter(wav_corr.values())))
                    aco_trace = (
                        [0.0] * 32
                        if preset.fault_type == FailureType.DROPOUT
                        else _downsample_1d(s0_corr, 32, mode="db_ae")
                    )
                    aco_json = json.dumps(aco_trace)
                    aco_sig_32 = np.asarray(aco_trace, dtype=np.float64)
                    aco_meta = {
                        "natural_mtc_gap": False,
                        "is_injected_fault": True,
                        "injected_missing_ratio": missing_ratio,
                    }

                elif preset.modality == Modality.POWER:
                    mtc_df = rc["mtc_df"]
                    # Slice local +/-2s slice to avoid copying entire MTC table 1,000+ times
                    mtc_win = mtc_df[
                        (mtc_df["time"] >= t0 - 2.0) & (mtc_df["time"] <= t1 + 2.0)
                    ].copy()
                    corr_mtc, pwr_inj_meta = corrupt_power_mtc_window(
                        mtc_win,
                        t0,
                        t1,
                        fault_type=preset.fault_type,
                        severity=severity,
                        rng=rng,
                    )
                    missing_ratio = float(pwr_inj_meta.get("injected_missing_ratio", 0.0))
                    if pwr_inj_meta.get("power_dropped"):
                        pwr_feats = {
                            "pwr_watt_mean": 0.0,
                            "pwr_watt_std": 0.0,
                            "pwr_watt_min": 0.0,
                            "pwr_watt_max": 0.0,
                            "pwr_watt_p95": 0.0,
                            "pwr_watt_slope": 0.0,
                            "pwr_sample_count": 0.0,
                            "pwr_gap_ratio": 1.0,
                        }
                        pwr_trace = [0.0] * 32
                        pwr_sig_32 = np.empty(0, dtype=np.float64)
                    else:
                        pwr_feats = extract_power_features(corr_mtc, t0, t1, nominal_hz=6.86)
                        pwr_trace, _ = _sample_mtc_trace(corr_mtc, "watt", t0, t1, 32, scale=1.0)
                        pwr_sig_32 = np.asarray(pwr_trace, dtype=np.float64)
                    feats.update(pwr_feats)
                    feats.update(extract_mtconnect_context_features(corr_mtc, t0, t1))
                    if pwr_inj_meta.get("power_dropped"):
                        _apply_power_linked_drop(
                            feats, drop_power_features=True, power_linked_cols=power_linked_cols
                        )
                    has_pwr = not bool(pwr_inj_meta.get("power_dropped"))
                    pwr_json = json.dumps(pwr_trace)
                    pwr_meta_eval = _power_meta_from_corr(
                        corr_mtc=corr_mtc,
                        t0=t0,
                        t1=t1,
                        fault_type=preset.fault_type,
                        severity=severity,
                        pwr_meta=pwr_inj_meta,
                        pwr_feats=pwr_feats,
                    )

                for k, v in list(feats.items()):
                    feats[k] = float(v) if (v is not None and np.isfinite(float(v))) else 0.0

                row_idx = len(bank_rows)
                record: dict[str, Any] = {
                    "preset": preset.name,
                    "modality": preset.modality.value,
                    "fault_type": preset.fault_type.value,
                    "severity": float(severity),
                    "run_id": run_id,
                    "window_id": wid,
                    "seq": int(row.seq),
                    "t_start_s": t0,
                    "t_end_s": t1,
                    "split": str(row.split),
                    "label": str(row.label),
                    "tool": str(row.tool),
                    "workpiece": str(row.workpiece),
                    "has_vibration": has_vib,
                    "has_acoustic": has_aco,
                    "has_power": has_pwr,
                    "has_mtconnect": bool(row.has_mtconnect),
                    "natural_mtc_gap": nat_gap,
                    "injected_missing_ratio": float(missing_ratio),
                    "clean_target_reliability": float(
                        clean_rel_by_wid[wid][preset.modality.value]
                    ),
                    "vibration_json": vib_json,
                    "acoustic_json": aco_json,
                    "power_json": pwr_json,
                    "mtconnect_json": mtc_json,
                }
                for col in model_cols:
                    record[col] = np.float32(feats[col])
                bank_rows.append(record)

                batch_dna_items.append(("vibration", vib_sig_32, vib_meta))
                batch_dna_targets.append((row_idx, "vib"))
                batch_dna_items.append(("acoustic", aco_sig_32, aco_meta))
                batch_dna_targets.append((row_idx, "aco"))
                batch_dna_items.append(("power", pwr_sig_32, pwr_meta_eval))
                batch_dna_targets.append((row_idx, "pwr"))

    # Batch evaluate Signal DNA once across all 8,688 channel-windows for crisp runtime & exact features
    dna_outputs = dna_model.predict_batch(batch_dna_items)
    for out_item, (row_idx, tag) in zip(dna_outputs, batch_dna_targets, strict=True):
        rec = bank_rows[row_idx]
        rec[f"sdna_{tag}_reliability"] = float(out_item["reliability"])
        rec[f"sdna_{tag}_failure_type"] = str(out_item["failure_type"])
        feat_names = (
            POWER_SIGNAL_DNA_FEATURE_NAMES if tag == "pwr" else SIGNAL_DNA_FEATURE_NAMES
        )
        sdna_feats = out_item["features"]
        for fname in feat_names:
            rec[f"sdna_{tag}_{fname}"] = np.float32(float(sdna_feats[fname]))

    bank_df = pd.DataFrame(bank_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bank_df.to_parquet(out_path, index=False, compression="zstd")
    file_size_bytes = out_path.stat().st_size

    # Verify reliability falls with severity for EVERY preset
    preset_summary: list[dict[str, Any]] = []
    all_monotonic = True
    for preset in FAULT_PRESETS:
        tag = (
            "vib"
            if preset.modality == Modality.VIBRATION
            else "aco"
            if preset.modality == Modality.ACOUSTIC
            else "pwr"
        )
        sub_p = bank_df[bank_df["preset"] == preset.name]
        clean_mean = float(sub_p[sub_p["severity"] == 0.5]["clean_target_reliability"].mean())
        sev05_mean = float(sub_p[sub_p["severity"] == 0.5][f"sdna_{tag}_reliability"].mean())
        sev10_mean = float(sub_p[sub_p["severity"] == 1.0][f"sdna_{tag}_reliability"].mean())
        falls = (clean_mean > sev05_mean) and (sev10_mean <= sev05_mean + 1e-9)
        if not falls:
            all_monotonic = False
        preset_summary.append(
            {
                "preset": preset.name,
                "modality": preset.modality.value,
                "fault_type": preset.fault_type.value,
                "clean_mean_reliability": round(clean_mean, 6),
                "sev_0_5_mean_reliability": round(sev05_mean, 6),
                "sev_1_0_mean_reliability": round(sev10_mean, 6),
                "monotone_fall": bool(falls),
            }
        )

    sha256_hex = hashlib.sha256(out_path.read_bytes()).hexdigest()
    wall_s = time.perf_counter() - t_wall0
    report = {
        "demo_runs": list(DEMO_RUNS),
        "window_count_per_preset_sev": len(clean_base_rows),
        "total_rows": len(bank_df),
        "model_feature_count": len(model_cols),
        "parquet_path": str(out_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "file_size_bytes": int(file_size_bytes),
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 4),
        "sha256": sha256_hex,
        "all_presets_monotone_fall": bool(all_monotonic),
        "wall_seconds": round(wall_s, 3),
        "presets": preset_summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build precomputed demo FAULT BANK parquet.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = build_fault_bank(seed=args.seed)
    print(json.dumps(rep, indent=2))
    if not rep["all_presets_monotone_fall"]:
        raise SystemExit("Fault bank reliability monotonicity verification FAILED.")


if __name__ == "__main__":
    main()
