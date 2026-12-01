"""Deterministic downsampled multi-modal signal store for UI replay (DEV splits only)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ingestion.loaders import load_mtc_df, load_wav_window, stream_acc_windows
from app.ingestion.models import RunManifest
from app.preprocessing.windowing import WindowSpec


def _downsample_1d(arr: np.ndarray, points: int, *, mode: str = "envelope") -> list[float]:
    """Deterministically downsample a 1D waveform to exact length `points`."""
    if points <= 0:
        raise ValueError("points must be positive")
    if arr.size == 0:
        return [0.0] * points

    vec = np.asarray(arr, dtype=np.float64)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    if vec.size < points:
        x_old = np.linspace(0.0, 1.0, num=vec.size)
        x_new = np.linspace(0.0, 1.0, num=points)
        interp = np.interp(x_new, x_old, vec)
        return [round(float(v), 4) for v in interp]

    chunks = np.array_split(vec, points)
    if mode == "rms":
        out = [float(np.sqrt(np.mean(np.square(c)))) for c in chunks]
    elif mode == "db_ae":
        # Acoustic RMS envelope mapped cleanly into relative dB scale anchored at 2e-5.
        out = [
            float(20.0 * np.log10(max(1e-6, float(np.sqrt(np.mean(np.square(c))))) / 2e-5))
            for c in chunks
        ]
    else:
        # Signed max-abs amplitude envelope per bucket preserves oscillation polarity cleanly.
        out = [float(c[int(np.argmax(np.abs(c)))]) for c in chunks]
    return [round(v, 4) for v in out]


def _sample_mtc_trace(
    mtc_df: pd.DataFrame,
    col: str,
    start_s: float,
    end_s: float,
    points: int,
    *,
    scale: float = 1.0,
) -> tuple[list[float], int]:
    """Sample step-held MTConnect series at `points` uniform timestamps in [start_s, end_s]."""
    if mtc_df.empty or col not in mtc_df.columns:
        return [0.0] * points, 0

    t_grid = np.linspace(start_s, end_s, num=points, dtype=np.float64)
    times = pd.to_numeric(mtc_df["time"], errors="coerce").to_numpy(dtype=np.float64)
    vals = pd.to_numeric(mtc_df[col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(times) & np.isfinite(vals)
    if not np.any(valid):
        return [0.0] * points, 0

    times_v = times[valid]
    vals_v = vals[valid] * scale
    in_win = int(np.sum((times_v >= start_s) & (times_v <= end_s)))

    # Zero-order hold (previous polled sample) matches controller polling semantics accurately.
    idx = np.searchsorted(times_v, t_grid, side="right") - 1
    idx = np.clip(idx, 0, len(vals_v) - 1)
    sampled = vals_v[idx]
    return [round(float(v), 4) for v in sampled], in_win


def build_run_signal_store(
    manifest: RunManifest,
    windows: Sequence[WindowSpec],
    *,
    split_name: str,
    points_per_window: int = 32,
) -> pd.DataFrame:
    """Extract UI-ready 32-point downsampled waveforms aligned to `windows` for one run."""
    if not windows:
        return pd.DataFrame()

    vib_stream = manifest.streams.get("vibration")
    aco_stream = manifest.streams.get("acoustic")
    mtc_stream = manifest.streams.get("mtconnect")
    bounds = [(w.start_s, w.end_s) for w in windows]

    if vib_stream and vib_stream.available and vib_stream.file_paths:
        vib_slices = stream_acc_windows(Path(vib_stream.file_paths[0]), bounds)
    else:
        vib_slices = [np.empty((0, 2)) for _ in windows]

    aco_sr = aco_stream.sample_rate_hz if aco_stream else 0.0
    s0_path: Path | None = None
    if aco_stream and aco_stream.available and aco_stream.file_paths:
        for ch, wp in zip(aco_stream.channels, aco_stream.file_paths, strict=True):
            if ch == "s0":
                s0_path = Path(wp)
                break
        if s0_path is None:
            s0_path = Path(aco_stream.file_paths[0])

    mtc_df = (
        load_mtc_df(Path(mtc_stream.file_paths[0]))
        if mtc_stream and mtc_stream.available and mtc_stream.file_paths
        else pd.DataFrame(columns=["time"])
    )

    rows: list[dict[str, Any]] = []
    for seq, win in enumerate(windows):
        vib_arr = vib_slices[seq]
        vib_1d = vib_arr[:, 0] if vib_arr.size > 0 else np.empty(0)
        vib_trace = _downsample_1d(vib_1d, points_per_window, mode="envelope")

        if s0_path is not None:
            s0_arr, _ = load_wav_window(s0_path, win.start_s, win.end_s, expected_sr=aco_sr)
        else:
            s0_arr = np.empty(0)
        aco_trace = _downsample_1d(s0_arr, points_per_window, mode="db_ae")

        pwr_trace, pwr_samples = _sample_mtc_trace(
            mtc_df, "watt", win.start_s, win.end_s, points_per_window, scale=1.0
        )
        # Feed_Rate in *_mtc.csv is mm/s; UI MachineInfo expects mm/min -> *60.0
        feed_trace, _ = _sample_mtc_trace(
            mtc_df, "Feed_Rate", win.start_s, win.end_s, points_per_window, scale=60.0
        )
        rpm_trace, _ = _sample_mtc_trace(
            mtc_df, "Spindle_Speed", win.start_s, win.end_s, points_per_window, scale=1.0
        )

        rows.append(
            {
                "window_id": win.window_id,
                "machine_config": win.machine_config,
                "run_id": win.run_id,
                "seq": seq,
                "split": split_name,
                "t_start_s": win.start_s,
                "t_end_s": win.end_s,
                "label": win.label.value,
                "tool": win.tool,
                "workpiece": win.workpiece,
                "spindle_rpm": round(float(np.mean(rpm_trace)), 2),
                "feed_mm_min": round(float(np.mean(feed_trace)), 2),
                "natural_mtc_gap": bool(pwr_samples == 0),
                "points_per_window": points_per_window,
                "vibration_json": json.dumps(vib_trace),
                "acoustic_json": json.dumps(aco_trace),
                "power_json": json.dumps(pwr_trace),
                "mtconnect_json": json.dumps(feed_trace),
            }
        )

    return pd.DataFrame(rows)


def build_dev_signal_store(
    manifests: Sequence[RunManifest],
    windows_by_run: dict[str, list[WindowSpec]],
    run_split_lookup: dict[str, str],
    *,
    points_per_window: int = 32,
    allowed_splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    """Build deterministic UI signal store strictly excluding held-out test runs."""
    frames: list[pd.DataFrame] = []
    for manifest in sorted(manifests, key=lambda m: m.run_id):
        split_name = run_split_lookup.get(manifest.run_id, "")
        if split_name not in allowed_splits:
            continue
        wins = windows_by_run.get(manifest.run_id, [])
        if not wins:
            continue
        df = build_run_signal_store(
            manifest,
            wins,
            split_name=split_name,
            points_per_window=points_per_window,
        )
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
