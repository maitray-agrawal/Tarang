"""Streaming loaders, validation, and synchronization checks for MSM raw datasets."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from app.ingestion.exceptions import (
    CorruptSensorFileError,
    MissingModalityError,
    SchemaMismatchError,
    TimestampAlignmentError,
)
from app.ingestion.models import (
    RAW_LABEL_TO_STATE,
    LabelInterval,
    RunManifest,
    SensorStreamDescriptor,
)

MTC_UNIT_METADATA: dict[str, str] = {
    "time": "SECOND",
    "watt": "WATT",
    "energy": "KILOWATT_HOUR",
    "Spindle_Speed": "REVOLUTION/MINUTE",
    "Feed_Rate": "MILLIMETER/SECOND",
    "Rapid_Speed": "MILLIMETER/SECOND",
    "S_Axis_Load": "PERCENT",
    "X_Axis_Load": "PERCENT",
    "Y_Axis_Load": "PERCENT",
    "Z_Axis_Load": "PERCENT",
    "smarms": "MILLIMETER/SECOND^2",
    "smapeak": "MILLIMETER/SECOND^2",
    "smvrms": "MILLIMETER/SECOND",
    "smdisp": "MILLIMETER",
    "smcrest": "PERCENT",
}


def discover_runs(raw_root: Path, machine_config: str = "imi_vm20i") -> list[Path]:
    """Return sorted run directories containing sensor/label files for a machine config."""
    machine_dir = raw_root / machine_config
    if not machine_dir.exists():
        raise MissingModalityError(f"Machine directory not found: {machine_dir}")

    def _run_sort_key(path: Path) -> tuple[int, str]:
        name = path.name
        if name.startswith("dataset") and name[7:].isdigit():
            return (int(name[7:]), name)
        return (999999, name)

    runs = [p for p in machine_dir.iterdir() if p.is_dir() and p.name.startswith("dataset")]
    runs.sort(key=_run_sort_key)
    return runs


def resolve_run_files(run_dir: Path) -> dict[str, Any]:
    """Locate required modality files inside a run directory."""
    if not run_dir.exists():
        raise MissingModalityError(f"Run directory not found: {run_dir}")

    acc_files = sorted(run_dir.glob("*_acc.csv"))
    wav_files = sorted(run_dir.glob("*_s*.wav"))
    mtc_files = sorted(run_dir.glob("*_mtc.csv"))
    ct_files = sorted(run_dir.glob("*_ct.csv"))
    label_path = run_dir / "label.csv"

    return {
        "acc": acc_files[0] if acc_files else None,
        "wavs": wav_files,
        "mtc": mtc_files[0] if mtc_files else None,
        "ct": ct_files[0] if ct_files else None,
        "label": label_path if label_path.exists() else None,
    }


def load_labels(label_path: Path) -> list[LabelInterval]:
    """Parse and validate cutting-path intervals from label.csv."""
    if not label_path.exists():
        raise MissingModalityError(f"Missing label.csv: {label_path}")

    with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = {str(col).strip() for col in (reader.fieldnames or [])}
        required = {"start", "end", "label"}
        missing = required - fieldnames
        if missing:
            raise SchemaMismatchError(
                f"label.csv {label_path} missing required columns: {sorted(missing)}"
            )

        intervals: list[LabelInterval] = []
        for idx, row in enumerate(reader, start=1):
            try:
                start_s = float(row["start"])
                end_s = float(row["end"])
            except (TypeError, ValueError) as exc:
                raise CorruptSensorFileError(
                    f"Non-numeric interval timestamps at row {idx} in {label_path}"
                ) from exc

            if (
                not (math.isfinite(start_s) and math.isfinite(end_s))
                or start_s < 0
                or end_s <= start_s
            ):
                raise CorruptSensorFileError(
                    f"Invalid interval [{start_s}, {end_s}] at row {idx} in {label_path}"
                )

            raw_lbl = str(row["label"]).strip()
            if raw_lbl not in RAW_LABEL_TO_STATE:
                raise SchemaMismatchError(
                    f"Unknown label code {raw_lbl!r} at row {idx} in {label_path}"
                )

            intervals.append(
                LabelInterval(
                    start_s=start_s,
                    end_s=end_s,
                    raw_label=raw_lbl,
                    state=RAW_LABEL_TO_STATE[raw_lbl],
                    direction=str(row.get("direction", "")).strip(),
                    spindle_rpm=float(row.get("N") or 0.0),
                    ap_mm=float(row.get("ap") or 0.0),
                    ae_mm=float(row.get("ae") or 0.0),
                    feed_mm_s=float(row.get("F") or 0.0),
                    teeth=int(float(row.get("Z") or 0)),
                    diameter_mm=float(row.get("D") or 0.0),
                    tool=str(row.get("Tool", "")).strip(),
                    workpiece=str(row.get("Workpiece", "")).strip(),
                )
            )

    if not intervals:
        raise CorruptSensorFileError(f"Empty label.csv: {label_path}")

    intervals.sort(key=lambda iv: (iv.start_s, iv.end_s))
    return intervals


def iter_acc_chunks(
    acc_path: Path, chunksize: int = 250_000
) -> Iterator[pd.DataFrame]:
    """Stream accelerometer CSV chunks while checking columns, NaNs, and monotonic time."""
    if not acc_path.exists():
        raise MissingModalityError(f"Missing accelerometer file: {acc_path}")

    prev_last_t: float | None = None
    yielded = False
    try:
        reader = pd.read_csv(acc_path, chunksize=chunksize)
        for chunk in reader:
            chunk.columns = [str(c).lstrip("\ufeff").strip() for c in chunk.columns]
            if not {"time", "acc0", "acc1"}.issubset(set(chunk.columns)):
                raise SchemaMismatchError(
                    f"Accelerometer {acc_path} expected ['time', 'acc0', 'acc1'], "
                    f"got {list(chunk.columns)}"
                )
            if chunk.empty:
                continue
            yielded = True
            vals = chunk[["time", "acc0", "acc1"]].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise CorruptSensorFileError(
                    f"Non-finite values (NaN/Inf) encountered in {acc_path}"
                )
            t_col = vals[:, 0]
            if prev_last_t is not None and t_col[0] <= prev_last_t:
                raise CorruptSensorFileError(
                    f"Non-monotonic timestamp across chunk boundary in {acc_path}: "
                    f"{t_col[0]} <= {prev_last_t}"
                )
            if len(t_col) > 1 and np.any(np.diff(t_col) <= 0):
                raise CorruptSensorFileError(
                    f"Non-monotonic timestamps inside chunk of {acc_path}"
                )
            prev_last_t = float(t_col[-1])
            yield chunk
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise CorruptSensorFileError(f"Malformed accelerometer CSV {acc_path}: {exc}") from exc

    if not yielded:
        raise CorruptSensorFileError(f"Empty accelerometer CSV: {acc_path}")


def inspect_acc_stream(acc_path: Path, chunksize: int = 250_000) -> SensorStreamDescriptor:
    """Measure exact duration, sample rate, and bounds of an acc.csv stream via chunking."""
    t_start: float | None = None
    t_end: float | None = None
    total_rows = 0
    dt_samples: list[float] = []
    prev_last_t: float | None = None

    for chunk in iter_acc_chunks(acc_path, chunksize=chunksize):
        t_arr = chunk["time"].to_numpy(dtype=np.float64)
        if t_start is None:
            t_start = float(t_arr[0])
        if prev_last_t is not None and len(dt_samples) < 4096:
            dt_samples.append(float(t_arr[0] - prev_last_t))
        prev_last_t = float(t_arr[-1])
        t_end = float(t_arr[-1])
        total_rows += len(chunk)
        if len(t_arr) > 1 and len(dt_samples) < 4096:
            dt_samples.extend(np.diff(t_arr[:1000]).tolist())

    assert t_start is not None and t_end is not None
    med_dt = float(np.median(dt_samples)) if dt_samples else 0.0
    sr_hz = round(1.0 / med_dt, 2) if med_dt > 0 else 0.0
    return SensorStreamDescriptor(
        modality="vibration",
        file_paths=[str(acc_path)],
        sample_rate_hz=sr_hz,
        duration_s=round(t_end - t_start, 6),
        t_start_s=round(t_start, 6),
        t_end_s=round(t_end, 6),
        sample_count=total_rows,
        channels=["acc0", "acc1"],
        unit="MILLIMETER/SECOND^2",
        available=True,
    )


def stream_acc_windows(
    acc_path: Path,
    windows: Sequence[tuple[float, float]],
    chunksize: int = 250_000,
) -> list[np.ndarray]:
    """Extract [start_s, end_s) vibration arrays for sorted non-overlapping/overlapping windows."""
    if not windows:
        return []

    buffers: list[list[np.ndarray]] = [[] for _ in windows]
    min_bounds = [w[0] for w in windows]
    max_bounds = [w[1] for w in windows]
    active_start_idx = 0

    for chunk in iter_acc_chunks(acc_path, chunksize=chunksize):
        arr = chunk[["time", "acc0", "acc1"]].to_numpy(dtype=np.float64)
        t_arr = arr[:, 0]
        c_min = float(t_arr[0])
        c_max = float(t_arr[-1])

        while active_start_idx < len(windows) and max_bounds[active_start_idx] <= c_min:
            active_start_idx += 1
        if active_start_idx >= len(windows):
            break

        for idx in range(active_start_idx, len(windows)):
            w_start = min_bounds[idx]
            w_end = max_bounds[idx]
            if w_start > c_max:
                break
            lo = int(np.searchsorted(t_arr, w_start, side="left"))
            hi = int(np.searchsorted(t_arr, w_end, side="left"))
            if hi > lo:
                buffers[idx].append(arr[lo:hi, 1:3])

    out: list[np.ndarray] = []
    for parts in buffers:
        if parts:
            out.append(np.concatenate(parts, axis=0))
        else:
            out.append(np.empty((0, 2), dtype=np.float64))
    return out


def load_acc_window(
    acc_path: Path, start_s: float, end_s: float, chunksize: int = 250_000
) -> np.ndarray:
    """Load vibration samples in [start_s, end_s) using streaming chunks."""
    if end_s <= start_s:
        raise ValueError(f"Window end {end_s} must exceed start {start_s}")
    return stream_acc_windows(acc_path, [(start_s, end_s)], chunksize=chunksize)[0]


def inspect_wav_streams(wav_paths: Sequence[Path]) -> SensorStreamDescriptor:
    """Validate WAV headers and edge samples across acoustic channels."""
    if not wav_paths:
        raise MissingModalityError("No acoustic .wav files found.")

    rates: set[int] = set()
    durations: list[float] = []
    frames_list: list[int] = []
    channels_names: list[str] = []

    for wp in sorted(wav_paths):
        try:
            info = sf.info(str(wp))
            with sf.SoundFile(str(wp), "r") as sfile:
                sample = sfile.read(min(1024, info.frames), dtype="float64")
                if not np.all(np.isfinite(sample)):
                    raise CorruptSensorFileError(f"Non-finite audio samples in {wp}")
        except CorruptSensorFileError:
            raise
        except Exception as exc:
            raise CorruptSensorFileError(f"Failed to read WAV file {wp}: {exc}") from exc

        if info.frames <= 0 or info.samplerate <= 0:
            raise CorruptSensorFileError(f"Invalid empty WAV stream: {wp}")
        rates.add(int(info.samplerate))
        durations.append(float(info.duration))
        frames_list.append(int(info.frames))
        stem_part = wp.stem.split("_")[-1]
        channels_names.append(stem_part)

    if len(rates) > 1:
        raise SchemaMismatchError(f"Mismatched WAV sample rates across channels: {sorted(rates)}")

    min_dur = min(durations)
    max_dur = max(durations)
    if max_dur - min_dur > 0.25:
        raise TimestampAlignmentError(
            f"Acoustic WAV channel duration spread too wide ({max_dur - min_dur:.3f}s)"
        )

    return SensorStreamDescriptor(
        modality="acoustic",
        file_paths=[str(p) for p in sorted(wav_paths)],
        sample_rate_hz=float(next(iter(rates))),
        duration_s=round(min_dur, 6),
        t_start_s=0.0,
        t_end_s=round(min_dur, 6),
        sample_count=min(frames_list),
        channels=channels_names,
        unit="NORMALIZED_PCM",
        available=True,
    )


def load_wav_window(
    wav_path: Path,
    start_s: float,
    end_s: float,
    expected_sr: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load an exact [start_s, end_s) audio slice via direct frame seeking."""
    if not wav_path.exists():
        raise MissingModalityError(f"Missing WAV file: {wav_path}")
    if end_s <= start_s or start_s < 0:
        raise ValueError(f"Invalid WAV window [{start_s}, {end_s}]")

    try:
        with sf.SoundFile(str(wav_path), "r") as sfile:
            sr = int(sfile.samplerate)
            if expected_sr is not None and abs(sr - expected_sr) > 1e-3:
                raise SchemaMismatchError(
                    f"WAV {wav_path} sample rate {sr} != expected {expected_sr}"
                )
            start_frame = int(round(start_s * sr))
            end_frame = int(round(end_s * sr))
            if start_frame >= sfile.frames:
                return np.empty((0,), dtype=np.float64), sr
            n_frames = min(end_frame, sfile.frames) - start_frame
            sfile.seek(start_frame)
            data = sfile.read(max(0, n_frames), dtype="float64")
            if data.ndim > 1:
                data = data[:, 0]
            if not np.all(np.isfinite(data)):
                raise CorruptSensorFileError(f"Non-finite audio samples in slice of {wav_path}")
            return data, sr
    except (SchemaMismatchError, CorruptSensorFileError):
        raise
    except Exception as exc:
        raise CorruptSensorFileError(f"Error slicing WAV {wav_path}: {exc}") from exc


def load_mtc_df(mtc_path: Path, *, allow_watt_as_current: bool = False) -> pd.DataFrame:
    """Load MTConnect CSV, preserving original electrical units (WATT, never AMPERE)."""
    if allow_watt_as_current:
        raise SchemaMismatchError(
            "Forbidden mapping: electrical true_power (WATT) cannot be converted or relabeled "
            "as Modality.current (AMPERE)."
        )
    if not mtc_path.exists():
        raise MissingModalityError(f"Missing MTConnect file: {mtc_path}")

    try:
        df = pd.read_csv(mtc_path)
    except Exception as exc:
        raise CorruptSensorFileError(f"Malformed MTConnect CSV {mtc_path}: {exc}") from exc

    if df.empty:
        raise CorruptSensorFileError(f"Empty MTConnect CSV: {mtc_path}")

    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    if "time" not in df.columns:
        raise SchemaMismatchError(f"MTConnect CSV {mtc_path} missing 'time' column.")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    if df["time"].isna().any():
        raise CorruptSensorFileError(f"Non-numeric or NaN timestamps in {mtc_path}")

    t_vals = df["time"].to_numpy(dtype=np.float64)
    if len(t_vals) > 1 and np.any(np.diff(t_vals) < 0):
        raise CorruptSensorFileError(f"Negative timestamp jump in MTConnect CSV {mtc_path}")

    df.attrs["units"] = {col: MTC_UNIT_METADATA.get(col, "RAW") for col in df.columns}
    df.attrs["electrical_is_power_watts"] = "watt" in df.columns
    df.attrs["current_amperes_available"] = False
    return df


def inspect_mtc_stream(mtc_path: Path) -> SensorStreamDescriptor:
    """Inspect MTConnect telemetry stream bounds and rate."""
    df = load_mtc_df(mtc_path)
    t_vals = df["time"].to_numpy(dtype=np.float64)
    diffs = np.diff(t_vals)
    pos_diffs = diffs[diffs > 0]
    med_dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0
    sr_hz = round(1.0 / med_dt, 3) if med_dt > 0 else 0.0
    has_watt = "watt" in df.columns
    note = (
        "Includes electrical true_power 'watt' (unit=WATT) and 'energy' (KILOWATT_HOUR); "
        "NOT Amperes."
        if has_watt
        else "MTConnect CNC state only."
    )
    return SensorStreamDescriptor(
        modality="mtconnect",
        file_paths=[str(mtc_path)],
        sample_rate_hz=sr_hz,
        duration_s=round(float(t_vals[-1] - t_vals[0]), 6),
        t_start_s=round(float(t_vals[0]), 6),
        t_end_s=round(float(t_vals[-1]), 6),
        sample_count=len(df),
        channels=list(df.columns),
        unit="MIXED(WATT,RPM,PERCENT,MM)",
        available=True,
        notes=note,
    )


def validate_and_describe_run(
    run_dir: Path,
    machine_config: str = "imi_vm20i",
    min_coverage_pct: float = 90.0,
) -> RunManifest:
    """Load metadata, validate alignment/coverage, and produce a verified RunManifest."""
    files = resolve_run_files(run_dir)
    if files["label"] is None:
        raise MissingModalityError(f"{run_dir} missing label.csv")
    if files["acc"] is None and machine_config == "imi_vm20i":
        raise MissingModalityError(f"{run_dir} missing *_acc.csv")
    if not files["wavs"]:
        raise MissingModalityError(f"{run_dir} missing *_s*.wav")
    if files["mtc"] is None:
        raise MissingModalityError(f"{run_dir} missing *_mtc.csv")

    labels = load_labels(files["label"])
    wav_desc = inspect_wav_streams(files["wavs"])
    mtc_desc = inspect_mtc_stream(files["mtc"])
    streams: dict[str, SensorStreamDescriptor] = {
        "acoustic": wav_desc,
        "mtconnect": mtc_desc,
    }
    if files["acc"] is not None:
        streams["vibration"] = inspect_acc_stream(files["acc"])

    if files["ct"] is not None:
        ct_df = pd.read_csv(files["ct"])
        t_ct = pd.to_numeric(ct_df.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float64)
        streams["current"] = SensorStreamDescriptor(
            modality="current",
            file_paths=[str(files["ct"])],
            sample_rate_hz=0.1,
            duration_s=round(float(t_ct[-1] - t_ct[0]), 6) if len(t_ct) > 1 else 0.0,
            t_start_s=round(float(t_ct[0]), 6),
            t_end_s=round(float(t_ct[-1]), 6),
            sample_count=len(ct_df),
            channels=list(ct_df.columns[1:]),
            unit="UNSPECIFIED_CT",
            available=True,
        )
    else:
        streams["current"] = SensorStreamDescriptor(
            modality="current",
            file_paths=[],
            sample_rate_hz=0.0,
            duration_s=0.0,
            t_start_s=0.0,
            t_end_s=0.0,
            sample_count=0,
            channels=[],
            unit="AMPERE",
            available=False,
            notes=(
                "No ct.csv / Amperes sensor present in this config; mtconnect carries "
                "watt (WATT) which is NOT mapped to current."
            ),
        )

    active_spans = [(s.t_start_s, s.t_end_s) for s in streams.values() if s.available]
    common_start = max(a for a, _ in active_spans)
    common_end = min(b for _, b in active_spans)
    max_end = max(b for _, b in active_spans)

    if common_end <= common_start:
        raise TimestampAlignmentError(
            f"Run {run_dir.name} has zero common timestamp overlap: {active_spans}"
        )

    time_coverage_pct = ((common_end - common_start) / max_end * 100.0) if max_end > 0 else 0.0

    total_lbl = 0.0
    covered_lbl = 0.0
    class_counts: Counter[str] = Counter()
    class_durations: defaultdict[str, float] = defaultdict(float)
    for iv in labels:
        dur = iv.end_s - iv.start_s
        total_lbl += dur
        covered_lbl += max(0.0, min(iv.end_s, common_end) - max(iv.start_s, common_start))
        class_counts[iv.state.value] += 1
        class_durations[iv.state.value] += dur

    label_coverage_pct = (covered_lbl / total_lbl * 100.0) if total_lbl > 0 else 0.0

    if time_coverage_pct < min_coverage_pct:
        raise TimestampAlignmentError(
            f"Run {run_dir.name} cross-modality coverage {time_coverage_pct:.2f}% "
            f"< {min_coverage_pct:.2f}%"
        )
    if label_coverage_pct < 99.0:
        raise TimestampAlignmentError(
            f"Run {run_dir.name} label intervals extend outside common sensor overlap "
            f"({label_coverage_pct:.2f}%)"
        )

    return RunManifest(
        machine_config=machine_config,
        run_id=run_dir.name,
        root_dir=str(run_dir),
        streams=streams,
        labels=labels,
        common_window_s=(round(common_start, 6), round(common_end, 6)),
        time_coverage_pct=round(time_coverage_pct, 3),
        label_coverage_pct=round(label_coverage_pct, 3),
        class_counts=dict(sorted(class_counts.items())),
        class_durations_s={k: round(v, 4) for k, v in sorted(class_durations.items())},
        workpiece=labels[0].workpiece if labels else "",
        tool=labels[0].tool if labels else "",
    )
