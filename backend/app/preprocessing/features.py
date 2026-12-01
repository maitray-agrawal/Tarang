"""Deterministic multi-modal feature extraction aligned with contract v1.1 (power in W)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.fft import dct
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
            f"{prefix}_spec_bandwidth_hz": np.nan,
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
    bandwidth = float(np.sqrt(np.sum(np.square(freqs - centroid) * power) / total_pow))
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
        f"{prefix}_spec_bandwidth_hz": bandwidth,
        f"{prefix}_spec_rolloff85_hz": rolloff,
        f"{prefix}_dom_freq_hz": dom_freq,
        f"{prefix}_spec_flatness": flatness,
        f"{prefix}_band_low_ratio": float(np.sum(power[low_mask]) / total_pow),
        f"{prefix}_band_mid_ratio": float(np.sum(power[mid_mask]) / total_pow),
        f"{prefix}_band_high_ratio": float(np.sum(power[high_mask]) / total_pow),
    }


@lru_cache(maxsize=16)
def _mel_filterbank(sr_hz: int, n_fft: int = 1024, n_mels: int = 40) -> np.ndarray:
    """Build deterministic Slaney-style triangular Mel filterbank without numba overhead."""
    f_min = 20.0
    f_max = sr_hz * 0.5
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = 700.0 * (np.power(10.0, mel_pts / 2595.0) - 1.0)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr_hz)

    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (fft_freqs - f_left) / max(1e-12, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-12, f_right - f_center)
        tri = np.maximum(0.0, np.minimum(up, down))
        norm = 2.0 / max(1e-12, f_right - f_left)
        fb[m - 1] = tri * norm
    return fb


def _extract_mfcc_stats(
    signal: np.ndarray,
    sr_hz: float,
    prefix: str,
    n_mfcc: int = 13,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> dict[str, float]:
    """Compute mean 13-band MFCCs for one acoustic channel using pure NumPy/SciPy."""
    if signal.size < 4 or sr_hz <= 0:
        return {f"{prefix}_mfcc_{i:02d}": np.nan for i in range(1, n_mfcc + 1)}

    arr = signal.astype(np.float64, copy=False)
    arr = arr - float(np.mean(arr))
    if arr.size < n_fft:
        arr = np.pad(arr, (0, n_fft - arr.size), mode="constant")

    n_frames = 1 + (arr.size - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop_length)[:, None]
    frames = arr[idx] * np.hanning(n_fft)[None, :]
    power = np.square(np.abs(np.fft.rfft(frames, axis=1)))
    mel_bank = _mel_filterbank(int(round(sr_hz)), n_fft=n_fft, n_mels=40)
    mel_energy = np.maximum(power @ mel_bank.T, 1e-12)
    log_mel = np.log(mel_energy)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    mean_mfcc = np.mean(mfccs, axis=0)
    return {f"{prefix}_mfcc_{i:02d}": float(mean_mfcc[i - 1]) for i in range(1, n_mfcc + 1)}


def extract_vibration_features(vib_arr: np.ndarray | None, sr_hz: float) -> dict[str, float]:
    """Extract features for accelerometer channels acc0, acc1."""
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
    """Extract spectral, temporal, and 13-band MFCC features for acoustic channels s0, s1, s2."""
    feats: dict[str, float] = {}
    for ch in ("s0", "s1", "s2"):
        arr = wav_channels.get(ch, np.empty(0))
        feats.update(_safe_spectral_stats(arr, sr_hz, f"aco_{ch}"))
        feats.update(_extract_mfcc_stats(arr, sr_hz, f"aco_{ch}", n_mfcc=13))
    return feats


def extract_power_features(
    mtc_df: pd.DataFrame,
    start_s: float,
    end_s: float,
    nominal_hz: float = 6.86,
) -> dict[str, float]:
    """Extract controller-reported electrical power (WATT) features per ARCHITECTURE.md."""
    nan_payload = {
        "pwr_watt_mean": np.nan,
        "pwr_watt_std": np.nan,
        "pwr_watt_min": np.nan,
        "pwr_watt_max": np.nan,
        "pwr_watt_p95": np.nan,
        "pwr_watt_slope": np.nan,
        "pwr_sample_count": 0.0,
        "pwr_gap_ratio": 1.0,
    }
    if "watt" not in mtc_df.columns or mtc_df.empty:
        return nan_payload

    win_dur = max(1e-6, end_s - start_s)
    direct = mtc_df[(mtc_df["time"] >= start_s) & (mtc_df["time"] <= end_s)]
    direct_vals = pd.to_numeric(direct["watt"], errors="coerce").dropna()
    sample_count = len(direct_vals)
    expected_samples = max(1.0, nominal_hz * win_dur)
    gap_ratio = max(0.0, min(1.0, 1.0 - (sample_count / expected_samples)))

    if sample_count > 0:
        t_vals = direct.loc[direct_vals.index, "time"].to_numpy(dtype=np.float64)
        w_vals = direct_vals.to_numpy(dtype=np.float64)
        slope = 0.0
        if len(w_vals) >= 2:
            dt = t_vals - float(np.mean(t_vals))
            denom = float(np.dot(dt, dt))
            if denom > 1e-12:
                slope = float(np.dot(dt, w_vals - float(np.mean(w_vals))) / denom)
        return {
            "pwr_watt_mean": float(np.mean(w_vals)),
            "pwr_watt_std": float(np.std(w_vals)),
            "pwr_watt_min": float(np.min(w_vals)),
            "pwr_watt_max": float(np.max(w_vals)),
            "pwr_watt_p95": float(np.percentile(w_vals, 95)),
            "pwr_watt_slope": slope,
            "pwr_sample_count": float(sample_count),
            "pwr_gap_ratio": float(gap_ratio),
        }

    # Natural polling gap spanning the full window: carry forward last known watt state
    prior = mtc_df[mtc_df["time"] < start_s]
    if prior.empty:
        return nan_payload
    prior_vals = pd.to_numeric(prior["watt"], errors="coerce").dropna()
    if prior_vals.empty:
        return nan_payload
    hold = float(prior_vals.iloc[-1])
    return {
        "pwr_watt_mean": hold,
        "pwr_watt_std": 0.0,
        "pwr_watt_min": hold,
        "pwr_watt_max": hold,
        "pwr_watt_p95": hold,
        "pwr_watt_slope": 0.0,
        "pwr_sample_count": 0.0,
        "pwr_gap_ratio": 1.0,
    }


def extract_mtconnect_context_features(
    mtc_df: pd.DataFrame, start_s: float, end_s: float
) -> dict[str, float]:
    """Extract non-forbidden MTConnect CNC & motor context telemetry over [start_s, end_s]."""
    sub = mtc_df[(mtc_df["time"] >= start_s) & (mtc_df["time"] <= end_s)]
    if sub.empty:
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
    feats.update(_stats("Spindle_Speed", "ctx_spindle_rpm"))
    feats.update(_stats("Feed_Rate", "ctx_feed_mm_s"))
    feats.update(_stats("S_Axis_Load", "ctx_s_load_pct"))
    feats.update(_stats("X_Axis_Load", "ctx_x_load_pct"))
    feats.update(_stats("Y_Axis_Load", "ctx_y_load_pct"))
    feats.update(_stats("Z_Axis_Load", "ctx_z_load_pct"))
    feats.update(_stats("smarms", "ctx_sm_acc_rms"))
    feats.update(_stats("smvrms", "ctx_sm_vel_rms"))
    feats["ctx_row_count"] = float(len(sub))
    return feats


def extract_mtconnect_features(
    mtc_df: pd.DataFrame, start_s: float, end_s: float
) -> dict[str, float]:
    """Backward-compatible wrapper returning both v1.1 power and MTConnect context features."""
    feats = extract_power_features(mtc_df, start_s, end_s)
    feats.update(extract_mtconnect_context_features(mtc_df, start_s, end_s))
    return feats


def extract_run_window_features(
    manifest: RunManifest, windows: Sequence[WindowSpec]
) -> pd.DataFrame:
    """Stream raw sensor files for one run and build a feature table aligned to WindowSpecs."""
    if not windows:
        return pd.DataFrame()

    vib_stream = manifest.streams.get("vibration")
    aco_stream = manifest.streams.get("acoustic")
    pwr_stream = manifest.streams.get("power")
    mtc_stream = manifest.streams.get("mtconnect")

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
    nominal_pwr_hz = (
        pwr_stream.sample_rate_hz
        if pwr_stream and pwr_stream.available and pwr_stream.sample_rate_hz > 0
        else 6.86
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

        has_power = bool(pwr_stream and pwr_stream.available and "watt" in mtc_df.columns)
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
            "has_power": has_power,
            "has_mtconnect": bool(not mtc_df.empty),
            "power_unit": "WATT" if has_power else "NONE",
        }
        row.update(extract_vibration_features(vib_arr, vib_sr))
        row.update(extract_acoustic_features(wav_dict, aco_sr))
        row.update(
            extract_power_features(mtc_df, win.start_s, win.end_s, nominal_hz=nominal_pwr_hz)
        )
        row.update(extract_mtconnect_context_features(mtc_df, win.start_s, win.end_s))
        rows.append(row)

    return pd.DataFrame(rows)
