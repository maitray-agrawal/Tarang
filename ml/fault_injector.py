"""Seeded raw-signal fault injector with disk cache and power-linked context handling."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.preprocessing.feature_groups import get_power_linked_context_columns  # noqa: E402
from app.preprocessing.features import (  # noqa: E402
    extract_acoustic_features,
    extract_mtconnect_context_features,
    extract_power_features,
    extract_vibration_features,
)
from app.schemas import FailureType, FaultSpec, Modality  # noqa: E402

DEFAULT_CACHE_DIR = REPO_ROOT / "artifacts" / "cache" / "fault_injector"
FEATURE_GROUPS_PATH = REPO_ROOT / "data" / "processed" / "feature_groups.json"

POWER_FAULT_TYPES: tuple[FailureType, ...] = (
    FailureType.DROPOUT,
    FailureType.INTERMITTENT,
    FailureType.STALE,
    FailureType.DRIFT,
    FailureType.SATURATION,
    FailureType.NOISE,
)


def _load_power_linked_cols(columns: Sequence[str] | None = None) -> list[str]:
    if FEATURE_GROUPS_PATH.exists():
        doc = json.loads(FEATURE_GROUPS_PATH.read_text(encoding="utf-8"))
        cols = doc.get("power_linked_context_columns")
        if isinstance(cols, list) and cols:
            return [str(c) for c in cols]
    if columns is not None:
        return get_power_linked_context_columns(columns)
    return []


def compute_fault_spec_hash(spec: FaultSpec) -> str:
    """Compute stable SHA-256 prefix uniquely identifying a FaultSpec."""
    payload = json.dumps(
        {
            "modality": spec.modality.value,
            "type": spec.type.value,
            "severity": round(float(spec.severity), 6),
            "start_s": round(float(spec.start_s), 6),
            "duration_s": None if spec.duration_s is None else round(float(spec.duration_s), 6),
            "seed": int(spec.seed),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _window_rng(run_id: str, window_id: str, spec: FaultSpec) -> np.random.Generator:
    token = f"{spec.seed}:{run_id}:{window_id}:{spec.modality.value}:{spec.type.value}"
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little", signed=False)
    return np.random.default_rng(seed_int)


def _fault_overlaps_window(spec: FaultSpec, t_start_s: float, t_end_s: float) -> bool:
    if spec.type == FailureType.NONE or spec.severity <= 0.0:
        return False
    fault_end = float("inf") if spec.duration_s is None else (spec.start_s + spec.duration_s)
    return (t_end_s >= spec.start_s) and (t_start_s <= fault_end)


def corrupt_1d_array(
    arr: np.ndarray,
    *,
    fault_type: FailureType,
    severity: float,
    rng: np.random.Generator,
    rail_abs: float | None = None,
) -> tuple[np.ndarray, float]:
    """Corrupt a 1D physical sensor array at raw sample level; return (array, missing_ratio)."""
    out = np.asarray(arr, dtype=np.float64).copy()
    n = out.size
    if n == 0 or fault_type == FailureType.NONE or severity <= 0.0:
        return out, 0.0

    sev = float(np.clip(severity, 0.0, 1.0))
    std = float(np.std(out))
    ref_scale = max(std, float(np.mean(np.abs(out))) * 0.25, 1e-4)

    if fault_type == FailureType.DROPOUT:
        return np.zeros_like(out), 1.0

    if fault_type == FailureType.INTERMITTENT:
        drop_frac = min(0.95, 0.15 + 0.75 * sev)
        n_drop = max(1, round(n * drop_frac))
        # Create 3 deterministic burst dropouts across the window.
        n_bursts = min(3, n)
        per_burst = max(1, n_drop // n_bursts)
        mask = np.zeros(n, dtype=bool)
        for _ in range(n_bursts):
            start = int(rng.integers(0, max(1, n - per_burst + 1)))
            mask[start : min(n, start + per_burst)] = True
        out[mask] = 0.0
        return out, float(np.mean(mask))

    if fault_type == FailureType.NOISE:
        sigma = (0.5 + 3.5 * sev) * ref_scale
        out = out + rng.normal(0.0, sigma, size=n)
        return out, 0.0

    if fault_type == FailureType.DRIFT:
        direction = 1.0 if rng.random() >= 0.5 else -1.0
        offset_end = direction * (0.75 + 3.25 * sev) * ref_scale
        ramp = np.linspace(0.1 * offset_end, offset_end, num=n, dtype=np.float64)
        out = out + ramp
        return out, 0.0

    if fault_type == FailureType.SATURATION:
        max_abs = float(np.max(np.abs(out)))
        rail = (
            rail_abs
            if rail_abs is not None
            else max(1e-4, max_abs * max(0.25, 0.85 - 0.55 * sev))
        )
        gain = 1.0 + 4.0 * sev
        out = np.clip(out * gain, -rail, rail)
        return out, 0.0

    if fault_type == FailureType.FLATLINE:
        anchor = float(out[0])
        if sev >= 0.35:
            out[:] = anchor
        else:
            split_idx = max(1, round((1.0 - max(0.5, sev)) * n))
            out[split_idx:] = float(out[split_idx])
        return out, 0.0

    if fault_type == FailureType.STALE:
        hold_len = max(2, min(n, round((0.12 + 0.85 * sev) * n)))
        for start in range(0, n, hold_len):
            out[start : min(n, start + hold_len)] = float(out[start])
        return out, 0.0

    return out, 0.0


def corrupt_power_mtc_window(
    mtc_df: pd.DataFrame,
    start_s: float,
    end_s: float,
    *,
    fault_type: FailureType,
    severity: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Corrupt `watt` inside [start_s, end_s] while separating natural MTConnect gaps."""
    sub = mtc_df[(mtc_df["time"] >= start_s) & (mtc_df["time"] <= end_s)]
    direct_valid = (
        pd.to_numeric(sub["watt"], errors="coerce").dropna()
        if "watt" in sub.columns
        else pd.Series(dtype=float)
    )
    natural_mtc_gap = len(direct_valid) == 0

    if fault_type == FailureType.NONE or severity <= 0.0:
        return mtc_df, {
            "natural_mtc_gap": bool(natural_mtc_gap),
            "is_injected_fault": False,
            "injected_fault_type": FailureType.NONE.value,
            "injected_missing_ratio": 0.0,
            "power_dropped": False,
        }

    out_df = mtc_df.copy()
    win_mask = (out_df["time"] >= start_s) & (out_df["time"] <= end_s)
    if "watt" not in out_df.columns:
        return out_df, {
            "natural_mtc_gap": True,
            "is_injected_fault": True,
            "injected_fault_type": fault_type.value,
            "injected_missing_ratio": 1.0,
            "power_dropped": fault_type == FailureType.DROPOUT,
        }

    w_series = pd.to_numeric(out_df.loc[win_mask, "watt"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    prior = pd.to_numeric(
        out_df.loc[out_df["time"] < start_s, "watt"], errors="coerce"
    ).dropna()
    fallback_val = float(prior.iloc[-1]) if not prior.empty else 1800.0

    # If window has no direct watt polls (natural gap) and fault is dropout, mark dropout cleanly.
    if w_series.size == 0:
        if fault_type in (FailureType.DROPOUT, FailureType.FLATLINE, FailureType.STALE):
            return out_df, {
                "natural_mtc_gap": True,
                "is_injected_fault": True,
                "injected_fault_type": fault_type.value,
                "injected_missing_ratio": 1.0 if fault_type == FailureType.DROPOUT else 0.0,
                "power_dropped": fault_type in (
                    FailureType.DROPOUT,
                    FailureType.FLATLINE,
                    FailureType.STALE,
                ),
            }
        # Synthesize synthetic sample timestamps inside [start_s, end_s] from prior level
        synthetic_t = np.linspace(start_s + 0.05, end_s - 0.05, num=6)
        base_vals = np.full(6, fallback_val, dtype=np.float64)
        corrupted_vals, miss_r = corrupt_1d_array(
            base_vals, fault_type=fault_type, severity=severity, rng=rng
        )
        add_df = pd.DataFrame({"time": synthetic_t, "watt": corrupted_vals})
        out_df = pd.concat([out_df, add_df], ignore_index=True).sort_values("time")
        return out_df, {
            "natural_mtc_gap": True,
            "is_injected_fault": True,
            "injected_fault_type": fault_type.value,
            "injected_missing_ratio": float(miss_r),
            "power_dropped": fault_type == FailureType.DROPOUT,
        }

    if fault_type == FailureType.DROPOUT:
        out_df.loc[win_mask, "watt"] = np.nan
        return out_df, {
            "natural_mtc_gap": bool(natural_mtc_gap),
            "is_injected_fault": True,
            "injected_fault_type": FailureType.DROPOUT.value,
            "injected_missing_ratio": 1.0,
            "power_dropped": True,
        }

    if fault_type == FailureType.STALE:
        # Power STALE = controller stops emitting new watt polls inside [start_s, end_s].
        valid_pos = np.where(win_mask & out_df["watt"].notna())[0]
        if valid_pos.size > 0 and severity < 0.45:
            keep_n = max(1, round((1.0 - min(0.85, severity + 0.35)) * valid_pos.size))
            drop_pos = valid_pos[keep_n:]
            out_df.loc[drop_pos, "watt"] = np.nan
        else:
            out_df.loc[win_mask, "watt"] = np.nan
        return out_df, {
            "natural_mtc_gap": bool(natural_mtc_gap),
            "is_injected_fault": True,
            "injected_fault_type": FailureType.STALE.value,
            "injected_missing_ratio": float(min(1.0, 0.35 + 0.65 * severity)),
            "power_dropped": bool(severity >= 0.8),
            "power_stale_no_new_samples": True,
        }

    clean_vals = np.nan_to_num(w_series, nan=fallback_val)
    corrupted, miss_r = corrupt_1d_array(
        clean_vals, fault_type=fault_type, severity=severity, rng=rng
    )
    if fault_type == FailureType.INTERMITTENT:
        # Mark intermittent dropped watt polls explicitly as NaN in MTConnect table
        zero_mask = (corrupted == 0.0) & (clean_vals != 0.0)
        w_out = clean_vals.copy()
        w_out[zero_mask] = np.nan
        out_df.loc[win_mask, "watt"] = w_out
        pwr_dropped = bool(np.all(np.isnan(w_out)) or severity >= 0.85)
    else:
        out_df.loc[win_mask, "watt"] = corrupted
        pwr_dropped = fault_type == FailureType.FLATLINE and severity >= 0.8

    return out_df, {
        "natural_mtc_gap": bool(natural_mtc_gap),
        "is_injected_fault": True,
        "injected_fault_type": fault_type.value,
        "injected_missing_ratio": float(miss_r),
        "power_dropped": bool(pwr_dropped),
    }


def _cache_file_path(
    cache_dir: Path, run_id: str, window_id: str, spec_hash: str
) -> Path:
    safe_run = run_id.replace("/", "_").replace("\\", "_")
    safe_win = window_id.replace("/", "_").replace("\\", "_")
    return cache_dir / safe_run / f"{safe_win}__{spec_hash}.json"


def _apply_power_linked_drop(
    features: dict[str, float],
    *,
    drop_power_features: bool,
    power_linked_cols: Sequence[str],
) -> list[str]:
    dropped: list[str] = []
    if drop_power_features:
        for k in list(features.keys()):
            if k.startswith("pwr_"):
                features[k] = 0.0 if k != "pwr_gap_ratio" else 1.0
                dropped.append(k)
    for col in power_linked_cols:
        if col in features:
            features[col] = 0.0
            dropped.append(col)
    return sorted(set(dropped))


def inject_fault_on_raw_window(
    *,
    run_id: str,
    window_id: str,
    t_start_s: float,
    t_end_s: float,
    spec: FaultSpec,
    vib_arr: np.ndarray | None = None,
    vib_sr_hz: float = 51200.0,
    wav_channels: dict[str, np.ndarray] | None = None,
    aco_sr_hz: float = 48000.0,
    mtc_df: pd.DataFrame | None = None,
    nominal_pwr_hz: float = 6.86,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Apply seeded FaultSpec at raw signal level, recompute features, and cache result."""
    spec_hash = compute_fault_spec_hash(spec)
    c_path = (
        _cache_file_path(cache_dir, run_id, window_id, spec_hash)
        if cache_dir is not None
        else None
    )
    if use_cache and c_path is not None and c_path.exists():
        cached = json.loads(c_path.read_text(encoding="utf-8"))
        cached["cache_hit"] = True
        return cached

    rng = _window_rng(run_id, window_id, spec)
    overlaps = _fault_overlaps_window(spec, t_start_s, t_end_s)
    eff_type = spec.type if overlaps else FailureType.NONE
    eff_sev = float(spec.severity) if overlaps else 0.0

    # Prepare clean copies
    vib_work = None if vib_arr is None else np.asarray(vib_arr, dtype=np.float64).copy()
    wav_work = (
        {ch: np.asarray(arr, dtype=np.float64).copy() for ch, arr in wav_channels.items()}
        if wav_channels is not None
        else {}
    )
    mtc_work = mtc_df.copy() if mtc_df is not None else pd.DataFrame(columns=["time"])

    vib_miss = 0.0
    aco_miss = 0.0
    pwr_meta: dict[str, Any] = {
        "natural_mtc_gap": False,
        "is_injected_fault": False,
        "injected_fault_type": FailureType.NONE.value,
        "injected_missing_ratio": 0.0,
        "power_dropped": False,
    }
    if "watt" in mtc_work.columns and not mtc_work.empty:
        sub_mtc = mtc_work[(mtc_work["time"] >= t_start_s) & (mtc_work["time"] <= t_end_s)]
        pwr_meta["natural_mtc_gap"] = (
            len(pd.to_numeric(sub_mtc["watt"], errors="coerce").dropna()) == 0
        )

    if overlaps and spec.modality == Modality.VIBRATION and vib_work is not None:
        if vib_work.ndim == 1:
            vib_work, vib_miss = corrupt_1d_array(
                vib_work, fault_type=eff_type, severity=eff_sev, rng=rng
            )
            vib_work = vib_work[:, None]
        else:
            miss_list = []
            for ch_idx in range(vib_work.shape[1]):
                col_corr, m_r = corrupt_1d_array(
                    vib_work[:, ch_idx], fault_type=eff_type, severity=eff_sev, rng=rng
                )
                vib_work[:, ch_idx] = col_corr
                miss_list.append(m_r)
            vib_miss = float(np.mean(miss_list)) if miss_list else 0.0

    elif overlaps and spec.modality == Modality.ACOUSTIC and wav_work:
        miss_list = []
        for ch in sorted(wav_work.keys()):
            wav_work[ch], m_r = corrupt_1d_array(
                wav_work[ch],
                fault_type=eff_type,
                severity=eff_sev,
                rng=rng,
                rail_abs=max(1e-4, 0.99 * (1.0 - 0.5 * eff_sev))
                if eff_type == FailureType.SATURATION
                else None,
            )
            miss_list.append(m_r)
        aco_miss = float(np.mean(miss_list)) if miss_list else 0.0

    elif overlaps and spec.modality == Modality.POWER:
        mtc_work, pwr_meta = corrupt_power_mtc_window(
            mtc_work,
            t_start_s,
            t_end_s,
            fault_type=eff_type,
            severity=eff_sev,
            rng=rng,
        )

    # Recompute all window features from the modified raw streams
    features: dict[str, float] = {}
    features.update(extract_vibration_features(vib_work, vib_sr_hz))
    if wav_work:
        features.update(extract_acoustic_features(wav_work, aco_sr_hz))
    else:
        features.update(extract_acoustic_features({}, aco_sr_hz))

    if pwr_meta["power_dropped"]:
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
    else:
        pwr_feats = extract_power_features(
            mtc_work, t_start_s, t_end_s, nominal_hz=nominal_pwr_hz
        )
    features.update(pwr_feats)
    features.update(extract_mtconnect_context_features(mtc_work, t_start_s, t_end_s))

    # Zero remaining NaNs from dropped/empty signals deterministically
    for k, v in list(features.items()):
        if v is None or not np.isfinite(float(v)):
            features[k] = 0.0
        else:
            features[k] = float(v)

    dropped_columns: list[str] = []
    if pwr_meta["power_dropped"]:
        linked_cols = _load_power_linked_cols(list(features.keys()))
        dropped_columns = _apply_power_linked_drop(
            features, drop_power_features=True, power_linked_cols=linked_cols
        )

    has_vibration = bool(vib_work is not None and vib_work.size > 0 and vib_miss < 0.99)
    has_acoustic = bool(wav_work and aco_miss < 0.99)
    has_power = bool(not pwr_meta["power_dropped"] and "watt" in mtc_work.columns)

    result: dict[str, Any] = {
        "run_id": run_id,
        "window_id": window_id,
        "t_start_s": float(t_start_s),
        "t_end_s": float(t_end_s),
        "fault_spec_hash": spec_hash,
        "cache_hit": False,
        "features": features,
        "meta": {
            "has_vibration": has_vibration,
            "has_acoustic": has_acoustic,
            "has_power": has_power,
            "has_mtconnect": bool(not mtc_work.empty),
            "natural_mtc_gap": bool(pwr_meta["natural_mtc_gap"]),
            "is_injected_fault": bool(overlaps),
            "injected_modality": spec.modality.value if overlaps else "none",
            "injected_fault_type": eff_type.value,
            "injected_severity": eff_sev,
            "injected_missing_ratio": float(
                vib_miss
                if spec.modality == Modality.VIBRATION
                else aco_miss
                if spec.modality == Modality.ACOUSTIC
                else pwr_meta["injected_missing_ratio"]
            )
            if overlaps
            else 0.0,
            "dropped_columns": dropped_columns,
        },
    }

    if c_path is not None:
        c_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def inject_fault_into_window(
    payload: dict[str, Any],
    *,
    spec: FaultSpec,
    run_id: str,
    window_id: str,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Lightweight hook callable by FaultService during DatasetFrameSource / ReplayService runs."""
    out = dict(payload)
    meta = dict(out.get("meta", {}))
    features = dict(out.get("features", {}))
    rng = _window_rng(run_id, window_id, spec)

    mod_key = spec.modality.value
    if mod_key in out and isinstance(out[mod_key], list):
        arr = np.asarray(out[mod_key], dtype=np.float64)
        corrupted, miss_r = corrupt_1d_array(
            arr, fault_type=spec.type, severity=spec.severity, rng=rng
        )
        out[mod_key] = [round(float(v), 4) for v in corrupted]
        meta[f"has_{mod_key}"] = bool(miss_r < 0.99 and spec.type != FailureType.DROPOUT)
        meta["is_injected_fault"] = spec.type != FailureType.NONE
        meta["injected_modality"] = mod_key if spec.type != FailureType.NONE else "none"
        meta["injected_fault_type"] = spec.type.value
        meta["injected_missing_ratio"] = float(miss_r)

    if spec.modality == Modality.POWER and spec.type != FailureType.NONE:
        base_cnt = float(features.get("pwr_sample_count", 7.0))
        sev = float(np.clip(spec.severity, 0.0, 1.0))
        if spec.type == FailureType.DROPOUT:
            features["pwr_sample_count"] = 0.0
            features["pwr_gap_ratio"] = 1.0
            meta["pwr_time_since_last_sample_s"] = 5.0
            meta["pwr_sample_jitter_s"] = 0.0
        elif spec.type == FailureType.STALE:
            new_cnt = 0.0 if sev >= 0.45 else max(1.0, round(base_cnt * (1.0 - 0.7 * sev)))
            features["pwr_sample_count"] = new_cnt
            features["pwr_gap_ratio"] = float(np.clip(1.0 - new_cnt / 6.86, 0.0, 1.0))
            meta["pwr_time_since_last_sample_s"] = round(0.55 + 2.0 * sev, 4)
            meta["pwr_sample_jitter_s"] = 0.0
        elif spec.type == FailureType.INTERMITTENT:
            new_cnt = max(0.0, round(base_cnt * max(0.05, 1.0 - 0.85 * sev)))
            features["pwr_sample_count"] = new_cnt
            features["pwr_gap_ratio"] = float(np.clip(1.0 - new_cnt / 6.86, 0.0, 1.0))
            meta["pwr_time_since_last_sample_s"] = round(0.15 + 0.65 * sev, 4)
            meta["pwr_sample_jitter_s"] = round(0.08 + 0.25 * sev, 4)
        meta["pwr_sample_count"] = float(features.get("pwr_sample_count", base_cnt))
        meta["pwr_gap_ratio"] = float(features.get("pwr_gap_ratio", 0.0))

    if spec.modality == Modality.POWER and spec.type in (
        FailureType.DROPOUT,
        FailureType.FLATLINE,
        FailureType.STALE,
    ):
        linked_cols = _load_power_linked_cols(list(features.keys()))
        _apply_power_linked_drop(
            features,
            drop_power_features=(spec.type == FailureType.DROPOUT or spec.severity >= 0.8),
            power_linked_cols=linked_cols,
        )
        meta["has_power"] = spec.type != FailureType.DROPOUT

    if cache_dir is not None:
        spec_hash = compute_fault_spec_hash(spec)
        c_path = _cache_file_path(cache_dir, run_id, window_id, spec_hash)
        c_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.write_text(
            json.dumps({"run_id": run_id, "window_id": window_id, "meta": meta}),
            encoding="utf-8",
        )

    out["meta"] = meta
    out["features"] = features
    return out
