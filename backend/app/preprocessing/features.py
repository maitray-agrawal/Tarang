"""Deterministic multi-modal feature extraction for vibration, acoustic, and MTConnect."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from app.ingestion.loaders import load_mtc_df, load_wav_window, stream_acc_windows
from app.ingestion.models import RunManifest
from app.preprocessing.windowing import WindowSpec


def _safe_spectral_stats(signal: np.ndarray, sr_hz: float, prefix: str) -> dict[str, float]:
    """Compute time-domain and FFT spectral summary features for a 1D signal."""
    n = len(signal)
    if n < 4 or sr_hz <= 0:
        return {
            f"{prefix}_rms": np.nan,
            f"{prefix}_peak": np.nan,
            f"{prefix}_crest": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_kurtosis": np.nan,
            f"{prefix}_skew": np.nan,
            f"{prefix}_zcr": np.nan,
            f"{prefix}_spec_centroid_hz": np.nan,
            f"{prefix}_spec_rolloff85_hz": np.nan,
            f"{prefix}_dom_freq_hz": np.nan,
            f"{prefix}_spec_flatness": np.nan,
            f"{prefix}_band_low_ratio": np.nan,
            f"{prefix}_band_mid_ratio": np.nan,
            f"{prefix}_band_high_ratio": np.nan,
        }

    centered = signal - float(np.mean(signal))
    rms = float(np.sqrt(np.mean(np.square(signal))))
    peak = float(np.max(np.abs(centered)))
    crest = float(peak / rms) if rms > 1e-12 else 0.0
    std = float(np.std(signal))
    kurt = float(kurtosis(centered, fisher=True, bias=False)) if std > 1e-12 else 0.0
    sk = float(skew(centered, bias=False)) if std > 1e-12 else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(centered)))))

    hann = np.hanning(n)
    spec = np.abs(np.fft.rfft(centered * hann))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr_hz)
    power = np.square(spec)
    total_pow = float(np.sum(power)) + 1e-18

    centroid = float(np.sum(freqs * power) / total_pow)
    dom_freq = float(freqs[int(np.argmax(power))])
    cum_pow = np.cumsum(power) / total_pow
    roll_idx = int(np.searchsorted(cum_pow, 0.85))
    rolloff = float(freqs[min(roll_idx, len(freqs) - 1)])

    pos_pow = np.maximum(power, 1e-18)
    flatness = float(np.exp(np.mean(np.log(pos_pow))) / (np.mean(pos_pow)))

    nyq = sr_hz * 0.5
    low_mask = freqs < (0.2 * nyq)
    mid_mask = (freqs >= (0.2 * nyq)) & (freqs < (0.5 * nyq))
    high_mask = freqs >= (0.5 * nyq)

    return {
        f"{prefix}_rms": rms,
        f"{prefix}_peak": peak,
        f"{prefix}_crest": crest,
        f"{prefix}_std": std,
        f"{prefix}_kurtosis": kurt,
        f"{prefix}_skew": sk,
        f"{prefix}_zcr": zcr,
        f"{prefix}_spec_centroid_hz": centroid,
        f"{prefix}_spec_rolloff85_hz": rolloff,
        f"{prefix}_dom_freq_hz": dom_freq,
        f"{prefix}_spec_flatness": flatness,
        f"{prefix}_band_low_ratio": float(np.sum(power[low_mask]) / total_pow),
        f"{prefix}_band_mid_ratio": float(np.sum(power[mid_mask]) / total_pow),
        f"{prefix}_band_high_ratio": float(np.sum(power[high_mask]) / total_pow),
    }


def extract_vibration_features(vib_arr: np.ndarray | None, sr_hz: float) -> dict[str, float]:
    """Extract features for triaxial/biaxial accelerometer channels acc0, acc1."""
    if vib_arr is None or vib_arr.size == 0:
        feats: dict[str, float] = {}
        feats.update(_safe_spectral_stats(np.empty(0), sr_hz, "vib_acc0"))
        feats.update(_safe_spectral_stats(np.empty(0), sr_hz, "vib_acc1"))
        return feats

    feats = _safe_spectral_stats(vib_arr[:, 0], sr_hz, "vib_acc0")
    if vib_arr.shape[1] > 1:
        feats.update(_safe_spectral_stats(vib_arr[:, 1], sr_hz, "vib_acc1"))
    return feats


def extract_acoustic_features(
    wav_channels: dict[str, np.ndarray], sr_hz: float
) -> dict[str, float]:
    """Extract spectral and temporal features for acoustic channels s0, s1, s2."""
    feats: dict[str, float] = {}
    for ch in ("s0", "s1", "s2"):
        arr = wav_channels.get(ch, np.empty(0))
        feats.update(_safe_spectral_stats(arr, sr_hz, f"aco_{ch}"))
    return feats


def extract_mtconnect_features(
    mtc_df: pd.DataFrame, start_s: float, end_s: float
) -> dict[str, float]:
    """Extract CNC telemetry & electrical power (WATT, never AMPERE) over [start_s, end_s]."""
    sub = mtc_df[(mtc_df["time"] >= start_s) & (mtc_df["time"] <= end_s)]
    if sub.empty:
        # Carry forward nearest preceding observation if polling straddles a 1s window
        prior = mtc_df[mtc_df["time"] < start_s]
        if not prior.empty:
            sub = prior.iloc[[-1]]

    def _stats(col: str, prefix: str) -> dict[str, float]:
        if col not in sub.columns or sub.empty:
            return {f"{prefix}_mean": np.nan, f"{prefix}_max": np.nan, f"{prefix}_std": np.nan}
        vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            return {f"{prefix}_mean": np.nan, f"{prefix}_max": np.nan, f"{prefix}_std": np.nan}
        return {
            f"{prefix}_mean": float(np.mean(vals)),
            f"{prefix}_max": float(np.max(vals)),
            f"{prefix}_std": float(np.std(vals)),
        }

    feats: dict[str, float] = {}
    feats.update(_stats("watt", "mtc_watt_W"))
    feats.update(_stats("Spindle_Speed", "mtc_spindle_rpm"))
    feats.update(_stats("Feed_Rate", "mtc_feed_mm_s"))
    feats.update(_stats("S_Axis_Load", "mtc_s_load_pct"))
    feats.update(_stats("X_Axis_Load", "mtc_x_load_pct"))
    feats.update(_stats("Y_Axis_Load", "mtc_y_load_pct"))
    feats.update(_stats("Z_Axis_Load", "mtc_z_load_pct"))
    feats.update(_stats("smarms", "mtc_sm_acc_rms"))
    feats.update(_stats("smvrms", "mtc_sm_vel_rms"))
    feats["mtc_row_count"] = float(len(sub))
    return feats


def extract_run_window_features(
    manifest: RunManifest, windows: Sequence[WindowSpec]
) -> pd.DataFrame:
    """Stream raw sensor files for one run and build a feature table aligned to WindowSpecs."""
    if not windows:
        return pd.DataFrame()

    vib_stream = manifest.streams.get("vibration")
    aco_stream = manifest.streams.get("acoustic")
    mtc_stream = manifest.streams.get("mtconnect")
    cur_stream = manifest.streams.get("current")

    bounds = [(w.start_s, w.end_s) for w in windows]
    if vib_stream and vib_stream.available and vib_stream.file_paths:
        vib_slices = stream_acc_windows(Path(vib_stream.file_paths[0]), bounds)
        vib_sr = vib_stream.sample_rate_hz
    else:
        vib_slices = [np.empty((0, 2)) for _ in windows]
        vib_sr = 0.0

    mtc_df = (
        load_mtc_df(Path(mtc_stream.file_paths[0]))
        if mtc_stream and mtc_stream.available and mtc_stream.file_paths
        else pd.DataFrame(columns=["time"])
    )

    wav_map: dict[str, Path] = {}
    aco_sr = aco_stream.sample_rate_hz if aco_stream else 0.0
    if aco_stream and aco_stream.available:
        for ch, wp in zip(aco_stream.channels, aco_stream.file_paths, strict=True):
            wav_map[ch] = Path(wp)

    rows: list[dict[str, Any]] = []
    for idx, win in enumerate(windows):
        vib_arr = vib_slices[idx]
        wav_dict: dict[str, np.ndarray] = {}
        for ch, wp in wav_map.items():
            arr, _ = load_wav_window(wp, win.start_s, win.end_s, expected_sr=aco_sr)
            wav_dict[ch] = arr

        row: dict[str, Any] = {
            "window_id": win.window_id,
            "machine_config": win.machine_config,
            "run_id": win.run_id,
            "t_start_s": win.start_s,
            "t_end_s": win.end_s,
            "label": win.label.value,
            "label_overlap_ratio": win.label_overlap_ratio,
            "tool": win.tool,
            "workpiece": win.workpiece,
            "has_vibration": bool(vib_arr.size > 0),
            "has_acoustic": bool(wav_dict and all(v.size > 0 for v in wav_dict.values())),
            "has_mtconnect": bool(not mtc_df.empty),
            "has_current": bool(cur_stream and cur_stream.available),
            "electrical_power_unit": "WATT" if "watt" in mtc_df.columns else "NONE",
        }
        row.update(extract_vibration_features(vib_arr, vib_sr))
        row.update(extract_acoustic_features(wav_dict, aco_sr))
        row.update(extract_mtconnect_features(mtc_df, win.start_s, win.end_s))
        rows.append(row)

    return pd.DataFrame(rows)
