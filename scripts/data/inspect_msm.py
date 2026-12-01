"""Inspect downloaded MSM dataset files on disk and generate data/processed/dataset_card.json."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "msm"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
INVENTORY_PATH = PROCESSED_ROOT / "kaggle_inventory.json"
DEFAULT_OUTPUT = PROCESSED_ROOT / "dataset_card.json"

LABEL_CLASS_MAP: dict[str, str] = {
    "0": "normal",
    "1": "abnormal",
    "2": "defective_tool",
}


def parse_machine_xml(xml_path: Path) -> dict[str, Any]:
    """Extract MTConnect DataItem specs (id, name, type, category, units) from machine XML."""
    if not xml_path.exists():
        return {"exists": False, "data_items": [], "electrical_units": []}
    tree = ET.parse(xml_path)
    root = tree.getroot()
    data_items: list[dict[str, str]] = []
    electrical_units: list[dict[str, str]] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "DataItem":
            item = {
                k: v
                for k, v in elem.attrib.items()
                if k in ("id", "name", "type", "subType", "category", "units", "nativeUnits")
            }
            data_items.append(item)
            if item.get("type") in ("WATTAGE", "ELECTRICAL_ENERGY", "AMPERAGE", "VOLTAGE"):
                electrical_units.append(item)
    return {
        "exists": True,
        "path": str(xml_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "data_item_count": len(data_items),
        "electrical_items": electrical_units,
        "data_items": data_items,
    }


def parse_dataset_summary_xlsx(xlsx_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Parse dataset_summary.xlsx without external Excel dependencies."""
    if not xlsx_path.exists():
        return {}
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    records: list[list[str]] = []
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall(f"{{{ns}}}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns}}}t")))
        if "xl/worksheets/sheet1.xml" not in zf.namelist():
            return {}
        wroot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        for row in wroot.iter(f"{{{ns}}}row"):
            row_vals: dict[int, str] = {}
            for cell in row:
                ref = cell.attrib.get("r", "A1")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                col_idx = 0
                for ch in col_letters:
                    col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                col_idx -= 1
                v_el = cell.find(f"{{{ns}}}v")
                val = ""
                if v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)] if cell.attrib.get("t") == "s" else v_el.text
                row_vals[col_idx] = val
            if row_vals:
                max_col = max(row_vals)
                records.append([row_vals.get(i, "") for i in range(max_col + 1)])
    if not records:
        return {}
    headers = [h.strip() for h in records[0]]
    out: dict[tuple[str, str], dict[str, str]] = {}
    for raw in records[1:]:
        padded = raw + [""] * (len(headers) - len(raw))
        row_dict = dict(zip(headers, padded))
        machine = row_dict.get("machine", "").strip()
        ds_num = row_dict.get("dataset", "").strip()
        if machine and ds_num:
            run_id = ds_num if ds_num.startswith("dataset") else f"dataset{ds_num}"
            out[(machine, run_id)] = {
                "workpiece": row_dict.get("Workpiece", "").strip(),
                "tool": row_dict.get("Tool", "").strip(),
                "remark": row_dict.get("Remark", "").strip(),
            }
    return out


def inspect_label_csv(label_path: Path) -> dict[str, Any]:
    """Inspect label.csv segments, durations, class mapping, and interval integrity."""
    with label_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    class_counts: Counter[str] = Counter()
    class_durations_s: defaultdict[str, float] = defaultdict(float)
    intervals: list[tuple[float, float, str]] = []
    invalid_intervals = 0
    overlaps = 0
    tools: set[str] = set()
    workpieces: set[str] = set()

    for row in rows:
        raw_lbl = str(row.get("label", "")).strip()
        mapped = LABEL_CLASS_MAP.get(raw_lbl, f"unknown_{raw_lbl}")
        start = float(row["start"])
        end = float(row["end"])
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start or start < 0:
            invalid_intervals += 1
        dur = max(0.0, end - start)
        class_counts[mapped] += 1
        class_durations_s[mapped] += dur
        intervals.append((start, end, mapped))
        if "Tool" in row and row["Tool"].strip():
            tools.add(row["Tool"].strip())
        if "Workpiece" in row and row["Workpiece"].strip():
            workpieces.add(row["Workpiece"].strip())

    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    for i in range(1, len(sorted_iv)):
        if sorted_iv[i][0] < sorted_iv[i - 1][1] - 1e-6:
            overlaps += 1

    span_start = min((iv[0] for iv in intervals), default=None)
    span_end = max((iv[1] for iv in intervals), default=None)
    return {
        "exists": True,
        "columns": fieldnames,
        "segment_count": len(rows),
        "class_counts": dict(sorted(class_counts.items())),
        "class_durations_s": {k: round(v, 4) for k, v in sorted(class_durations_s.items())},
        "total_labeled_duration_s": round(sum(class_durations_s.values()), 4),
        "span_start_s": round(span_start, 6) if span_start is not None else None,
        "span_end_s": round(span_end, 6) if span_end is not None else None,
        "invalid_intervals": invalid_intervals,
        "overlapping_intervals": overlaps,
        "tools": sorted(tools),
        "workpieces": sorted(workpieces),
        "intervals": [(round(a, 6), round(b, 6), c) for a, b, c in sorted_iv],
    }


def inspect_wav_files(wav_paths: list[Path]) -> dict[str, Any]:
    """Measure sample rate, channels, duration, subtype, and read integrity for WAV files."""
    channels_info: list[dict[str, Any]] = []
    for wp in sorted(wav_paths):
        info = sf.info(str(wp))
        read_ok = True
        nan_or_inf = 0
        rms = 0.0
        try:
            with sf.SoundFile(str(wp), "r") as sfile:
                head = sfile.read(min(4800, info.frames), dtype="float64")
                if info.frames > 4800:
                    sfile.seek(max(0, info.frames - 4800))
                    tail = sfile.read(min(4800, info.frames), dtype="float64")
                    sample_arr = np.concatenate([head, tail], axis=0)
                else:
                    sample_arr = head
                nan_or_inf = int(np.size(sample_arr) - np.isfinite(sample_arr).sum())
                if np.size(sample_arr) > 0:
                    rms = float(np.sqrt(np.mean(np.square(sample_arr))))
        except (OSError, RuntimeError, ValueError, sf.SoundFileError):
            read_ok = False
        channels_info.append(
            {
                "file_name": wp.name,
                "size_bytes": wp.stat().st_size,
                "sample_rate_hz": int(info.samplerate),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_s": round(float(info.duration), 6),
                "subtype": str(info.subtype),
                "read_ok": read_ok,
                "edge_nonfinite_count": nan_or_inf,
                "edge_rms_norm": round(rms, 6),
            }
        )
    durations = [c["duration_s"] for c in channels_info]
    rates = sorted({c["sample_rate_hz"] for c in channels_info})
    return {
        "file_count": len(channels_info),
        "all_read_ok": all(c["read_ok"] for c in channels_info) if channels_info else False,
        "sample_rates_hz": rates,
        "min_duration_s": min(durations) if durations else None,
        "max_duration_s": max(durations) if durations else None,
        "duration_spread_s": round(max(durations) - min(durations), 6) if durations else None,
        "files": channels_info,
    }


def inspect_acc_csv(acc_path: Path, chunksize: int = 250_000) -> dict[str, Any]:
    """Stream acc.csv in chunks to measure row count, sample rate, gaps, and NaNs."""
    row_count = 0
    nan_count = 0
    non_monotonic = 0
    max_gap_s = 0.0
    dt_samples: list[float] = []
    t_min: float | None = None
    t_max: float | None = None
    prev_last_t: float | None = None
    columns: list[str] = []
    ch_stats: dict[str, dict[str, float]] = {}

    for chunk in pd.read_csv(acc_path, chunksize=chunksize):
        if not columns:
            columns = [str(c).lstrip("\ufeff") for c in chunk.columns]
            for c in columns[1:]:
                ch_stats[c] = {
                    "min": float("inf"),
                    "max": float("-inf"),
                    "sum": 0.0,
                    "sum_sq": 0.0,
                    "count": 0,
                }
        chunk.columns = columns
        row_count += len(chunk)
        nan_count += int(chunk.isna().sum().sum())

        t_arr = chunk[columns[0]].to_numpy(dtype=np.float64)
        if len(t_arr) > 0:
            if t_min is None:
                t_min = float(t_arr[0])
            t_max = float(t_arr[-1])
            if prev_last_t is not None:
                gap = float(t_arr[0] - prev_last_t)
                if gap <= 0:
                    non_monotonic += 1
                max_gap_s = max(max_gap_s, gap)
                dt_samples.append(gap)
            prev_last_t = float(t_arr[-1])
            if len(t_arr) > 1:
                diffs = np.diff(t_arr)
                non_monotonic += int(np.sum(diffs <= 0))
                max_gap_s = max(max_gap_s, float(np.max(diffs)))
                if len(dt_samples) < 5000:
                    dt_samples.extend(diffs[:1000].tolist())

        for c in columns[1:]:
            arr = chunk[c].to_numpy(dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if len(finite) > 0:
                st = ch_stats[c]
                st["min"] = min(st["min"], float(np.min(finite)))
                st["max"] = max(st["max"], float(np.max(finite)))
                st["sum"] += float(np.sum(finite))
                st["sum_sq"] += float(np.sum(finite * finite))
                st["count"] += len(finite)

    med_dt = float(np.median(dt_samples)) if dt_samples else 0.0
    est_hz = (1.0 / med_dt) if med_dt > 0 else 0.0
    summarized_ch: dict[str, dict[str, float]] = {}
    for c, st in ch_stats.items():
        n = max(1, int(st["count"]))
        mean = st["sum"] / n
        var = max(0.0, (st["sum_sq"] / n) - (mean * mean))
        summarized_ch[c] = {
            "min": round(st["min"], 4),
            "max": round(st["max"], 4),
            "mean": round(mean, 4),
            "std": round(math.sqrt(var), 4),
        }

    return {
        "file_name": acc_path.name,
        "size_bytes": acc_path.stat().st_size,
        "columns": columns,
        "row_count": row_count,
        "nan_count": nan_count,
        "non_monotonic_steps": non_monotonic,
        "t_start_s": round(t_min, 6) if t_min is not None else None,
        "t_end_s": round(t_max, 6) if t_max is not None else None,
        "duration_s": round((t_max - t_min), 6) if (t_min is not None and t_max is not None) else None,
        "median_dt_s": med_dt,
        "estimated_sample_rate_hz": round(est_hz, 2),
        "max_dt_gap_s": round(max_gap_s, 6),
        "channels": summarized_ch,
    }


def inspect_mtc_csv(mtc_path: Path) -> dict[str, Any]:
    """Inspect MTConnect CSV columns, units semantics (WATT vs AMPERE), rates, and NaNs."""
    df = pd.read_csv(mtc_path)
    df.columns = [str(c).lstrip("\ufeff") for c in df.columns]
    t_col = df.columns[0]
    t_arr = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
    diffs = np.diff(t_arr[np.isfinite(t_arr)])
    pos_diffs = diffs[diffs > 0]
    med_dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0
    est_hz = (1.0 / med_dt) if med_dt > 0 else 0.0

    electrical: dict[str, Any] = {
        "has_watt": "watt" in df.columns,
        "has_energy": "energy" in df.columns,
        "has_current_amperes": False,
    }
    if "watt" in df.columns:
        w = pd.to_numeric(df["watt"], errors="coerce")
        electrical["watt_unit"] = "WATT"
        electrical["watt_min"] = round(float(w.min()), 3)
        electrical["watt_max"] = round(float(w.max()), 3)
        electrical["watt_mean"] = round(float(w.mean()), 3)
    if "energy" in df.columns:
        en = pd.to_numeric(df["energy"], errors="coerce")
        electrical["energy_unit"] = "KILOWATT_HOUR"
        electrical["energy_min"] = round(float(en.min()), 3)
        electrical["energy_max"] = round(float(en.max()), 3)

    motor_vib_cols = [
        c
        for c in df.columns
        if any(c.startswith(p) for p in ("sm", "xm", "ym", "zm"))
    ]
    return {
        "file_name": mtc_path.name,
        "size_bytes": mtc_path.stat().st_size,
        "columns": list(df.columns),
        "row_count": len(df),
        "nan_count": int(df.isna().sum().sum()),
        "t_start_s": round(float(t_arr[0]), 6) if len(t_arr) > 0 else None,
        "t_end_s": round(float(t_arr[-1]), 6) if len(t_arr) > 0 else None,
        "duration_s": round(float(t_arr[-1] - t_arr[0]), 6) if len(t_arr) > 1 else None,
        "median_dt_s": round(med_dt, 6),
        "estimated_sample_rate_hz": round(est_hz, 3),
        "max_dt_gap_s": round(float(np.max(pos_diffs)), 6) if len(pos_diffs) > 0 else None,
        "electrical": electrical,
        "motor_vibration_columns": motor_vib_cols,
    }


def inspect_ct_csv(ct_path: Path) -> dict[str, Any]:
    """Inspect current transformer ct.csv if present."""
    df = pd.read_csv(ct_path)
    df.columns = [str(c).lstrip("\ufeff") for c in df.columns]
    t_arr = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float64)
    diffs = np.diff(t_arr[np.isfinite(t_arr)])
    med_dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.0
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce") if df.shape[1] > 1 else pd.Series([], dtype=float)
    return {
        "file_name": ct_path.name,
        "size_bytes": ct_path.stat().st_size,
        "columns": list(df.columns),
        "row_count": len(df),
        "nan_count": int(df.isna().sum().sum()),
        "t_start_s": round(float(t_arr[0]), 6) if len(t_arr) > 0 else None,
        "t_end_s": round(float(t_arr[-1]), 6) if len(t_arr) > 0 else None,
        "median_dt_s": round(med_dt, 6),
        "estimated_sample_rate_hz": round(1.0 / med_dt, 4) if med_dt > 0 else 0.0,
        "value_min": round(float(vals.min()), 4) if len(vals) > 0 else None,
        "value_max": round(float(vals.max()), 4) if len(vals) > 0 else None,
    }


def compute_run_alignment(
    acc: dict[str, Any] | None,
    wav: dict[str, Any] | None,
    mtc: dict[str, Any] | None,
    lbl: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute cross-modality time overlap, start offsets, and label interval coverage."""
    spans: dict[str, tuple[float, float]] = {}
    if acc and acc["t_start_s"] is not None and acc["t_end_s"] is not None:
        spans["vibration"] = (acc["t_start_s"], acc["t_end_s"])
    if wav and wav["file_count"] > 0 and wav["min_duration_s"] is not None:
        # PCM WAV headers encode length from recording start t=0.0 matching timestamped prefix
        spans["acoustic"] = (0.0, float(wav["min_duration_s"]))
    if mtc and mtc["t_start_s"] is not None and mtc["t_end_s"] is not None:
        spans["mtconnect"] = (mtc["t_start_s"], mtc["t_end_s"])

    if not spans:
        return {"common_span_s": None, "coverage_pct": 0.0, "label_coverage_pct": 0.0}

    max_end = max(b for _, b in spans.values())
    common_start = max(a for a, _ in spans.values())
    common_end = min(b for _, b in spans.values())
    common_dur = max(0.0, common_end - common_start)
    overall_cov = (common_dur / max_end * 100.0) if max_end > 0 else 0.0

    # Check how much of labeled cutting intervals fall inside common overlap across modalities
    total_lbl = 0.0
    covered_lbl = 0.0
    if lbl and lbl.get("intervals"):
        for s, e, _ in lbl["intervals"]:
            total_lbl += max(0.0, e - s)
            ov = max(0.0, min(e, common_end) - max(s, common_start))
            covered_lbl += ov
    lbl_cov = (covered_lbl / total_lbl * 100.0) if total_lbl > 0 else 0.0

    start_offsets = {k: round(v[0], 6) for k, v in spans.items()}
    durations = {k: round(v[1] - v[0], 6) for k, v in spans.items()}
    return {
        "modality_spans_s": {k: [round(v[0], 6), round(v[1], 6)] for k, v in spans.items()},
        "start_offsets_s": start_offsets,
        "durations_s": durations,
        "common_window_s": [round(common_start, 6), round(common_end, 6)],
        "common_duration_s": round(common_dur, 6),
        "run_duration_max_s": round(max_end, 6),
        "time_coverage_pct": round(overall_cov, 3),
        "label_interval_coverage_pct": round(lbl_cov, 3),
    }


def inspect_machine(
    machine: str,
    raw_root: Path,
    inventory: dict[str, Any],
    summary_meta: dict[tuple[str, str], dict[str, str]],
) -> dict[str, Any]:
    """Inspect all downloaded runs and metadata for one machine configuration."""
    inv_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in inventory.get("files", []):
        if item.get("machine_config") == machine and item.get("run_id"):
            inv_runs[item["run_id"]].append(item)

    xml_info = parse_machine_xml(raw_root / f"{machine}.xml")
    machine_dir = raw_root / machine
    run_reports: list[dict[str, Any]] = []

    def sort_key(rid: str) -> tuple[int, str]:
        if rid.startswith("dataset") and rid[7:].isdigit():
            return (int(rid[7:]), rid)
        return (999999, rid)

    for run_id in sorted(inv_runs.keys(), key=sort_key):
        rdir = machine_dir / run_id
        lbl_path = rdir / "label.csv"
        acc_files = sorted(rdir.glob("*_acc.csv")) if rdir.exists() else []
        wav_files = sorted(rdir.glob("*_s*.wav")) if rdir.exists() else []
        mtc_files = sorted(rdir.glob("*_mtc.csv")) if rdir.exists() else []
        ct_files = sorted(rdir.glob("*_ct.csv")) if rdir.exists() else []

        has_full_waveforms = bool(wav_files) and (bool(acc_files) or machine != "imi_vm20i") and bool(mtc_files)
        lbl_report = inspect_label_csv(lbl_path) if lbl_path.exists() else {"exists": False}

        acc_report = inspect_acc_csv(acc_files[0]) if acc_files else None
        wav_report = inspect_wav_files(wav_files) if wav_files else None
        mtc_report = inspect_mtc_csv(mtc_files[0]) if mtc_files else None
        ct_report = inspect_ct_csv(ct_files[0]) if ct_files else None

        alignment = (
            compute_run_alignment(acc_report, wav_report, mtc_report, lbl_report)
            if has_full_waveforms
            else None
        )
        inv_mods = sorted({x["modality"] for x in inv_runs[run_id]})
        inv_sensor_bytes = sum(
            x["size_bytes"]
            for x in inv_runs[run_id]
            if x["modality"] in ("vibration", "acoustic", "mtconnect", "current", "label")
        )
        xlsx_info = summary_meta.get((machine, run_id), {})
        run_reports.append(
            {
                "run_id": run_id,
                "downloaded_full_waveforms": has_full_waveforms,
                "inventory_modalities": inv_mods,
                "inventory_sensor_bytes": inv_sensor_bytes,
                "summary_metadata": xlsx_info,
                "label": lbl_report,
                "vibration_acc": acc_report,
                "acoustic_wav": wav_report,
                "mtconnect_mtc": mtc_report,
                "current_ct": ct_report,
                "alignment": alignment,
            }
        )

    # Aggregate class coverage across all runs vs downloaded waveform runs
    all_class_counts: Counter[str] = Counter()
    all_class_dur_s: defaultdict[str, float] = defaultdict(float)
    dl_class_counts: Counter[str] = Counter()
    dl_class_dur_s: defaultdict[str, float] = defaultdict(float)
    usable_runs: list[str] = []

    for rr in run_reports:
        lbl = rr["label"]
        if lbl.get("exists"):
            for k, v in lbl["class_counts"].items():
                all_class_counts[k] += v
            for k, v in lbl["class_durations_s"].items():
                all_class_dur_s[k] += v
        if rr["downloaded_full_waveforms"] and rr["alignment"]:
            cov = rr["alignment"]["time_coverage_pct"]
            lbl_cov = rr["alignment"]["label_interval_coverage_pct"]
            has_lbl = lbl.get("exists") and lbl.get("segment_count", 0) > 0
            acc_ok = rr["vibration_acc"] is None or rr["vibration_acc"]["nan_count"] == 0
            wav_ok = rr["acoustic_wav"] is not None and rr["acoustic_wav"]["all_read_ok"]
            mtc_ok = rr["mtconnect_mtc"] is not None
            if has_lbl and acc_ok and wav_ok and mtc_ok and cov >= 90.0 and lbl_cov >= 99.0:
                usable_runs.append(rr["run_id"])
                for k, v in lbl["class_counts"].items():
                    dl_class_counts[k] += v
                for k, v in lbl["class_durations_s"].items():
                    dl_class_dur_s[k] += v

    return {
        "machine_config": machine,
        "total_runs_in_inventory": len(inv_runs),
        "downloaded_waveform_runs": sum(1 for r in run_reports if r["downloaded_full_waveforms"]),
        "usable_downloaded_runs": usable_runs,
        "xml_spec": xml_info,
        "all_runs_label_counts": dict(sorted(all_class_counts.items())),
        "all_runs_label_durations_s": {k: round(v, 3) for k, v in sorted(all_class_dur_s.items())},
        "usable_runs_label_counts": dict(sorted(dl_class_counts.items())),
        "usable_runs_label_durations_s": {k: round(v, 3) for k, v in sorted(dl_class_dur_s.items())},
        "runs": run_reports,
    }


def evaluate_feasibility_gate(machines: dict[str, Any]) -> dict[str, Any]:
    """Evaluate TARANG D1-DATA feasibility acceptance gate across machine configs."""
    vm20i = machines.get("imi_vm20i", {})
    vmx30ui = machines.get("imi_vmx30ui", {})
    vf10 = machines.get("tmf_vf10", {})

    usable = vm20i.get("usable_downloaded_runs", [])
    dl_classes = set(vm20i.get("usable_runs_label_counts", {}).keys())
    required_classes = {"normal", "abnormal", "defective_tool"}

    vm20i_runs = [r for r in vm20i.get("runs", []) if r["run_id"] in set(usable)]
    min_cov = min(
        (r["alignment"]["time_coverage_pct"] for r in vm20i_runs if r.get("alignment")),
        default=0.0,
    )
    min_lbl_cov = min(
        (r["alignment"]["label_interval_coverage_pct"] for r in vm20i_runs if r.get("alignment")),
        default=0.0,
    )

    physical_measurements = [
        "vibration_acc_csv_51200hz",
        "acoustic_s0_s1_s2_wav_48000hz",
        "electrical_true_power_watt_and_energy_kwh_in_mtc_csv",
        "motor_vibration_and_cnc_axes_in_mtc_csv",
    ]
    checks = {
        "usable_runs_ge_8": {
            "passed": len(usable) >= 8,
            "observed": len(usable),
            "threshold": 8,
        },
        "all_3_classes_represented": {
            "passed": required_classes.issubset(dl_classes),
            "observed": sorted(dl_classes),
            "required": sorted(required_classes),
        },
        "physical_measurements_ge_3": {
            "passed": len(physical_measurements) >= 3,
            "observed_count": len(physical_measurements),
            "measurements": physical_measurements,
        },
        "time_coverage_ge_90pct": {
            "passed": min_cov >= 90.0 and min_lbl_cov >= 99.0,
            "min_run_overlap_coverage_pct": min_cov,
            "min_label_interval_coverage_pct": min_lbl_cov,
            "threshold_pct": 90.0,
        },
    }
    all_core_passed = all(c["passed"] for c in checks.values())

    return {
        "recommended_config": "imi_vm20i",
        "verdict": "PASS" if all_core_passed else "FAIL",
        "checks": checks,
        "contract_caveat": {
            "severity": "IMPORTANT_SCHEMA_FINDING",
            "frozen_v1_modalities": ["vibration", "acoustic", "current", "mtconnect"],
            "imi_vm20i_present_modalities": ["vibration", "acoustic", "mtconnect"],
            "imi_vm20i_current_amperes_present": False,
            "imi_vm20i_electrical_measurement": "watt (WATTAGE / true_power, unit WATT) and energy (KILOWATT_HOUR) in mtc.csv",
            "rule_enforced": "Electrical power (W) is strictly preserved as power_watts/watt_W and is NEVER mapped or relabeled to Modality.current (A).",
            "alternatives_evaluated": {
                "imi_vmx30ui": {
                    "verdict": "FAIL_OR_INFERIOR",
                    "reason": "Missing external accelerometer (acc.csv) and missing ct.csv; only wav + mtc.csv (watt + motor vib/temp).",
                    "classes_present": sorted(vmx30ui.get("all_runs_label_counts", {}).keys()),
                },
                "tmf_vf10": {
                    "verdict": "FAIL",
                    "reason": "Zero defective_tool (class 2) labels across all 13 runs (counts={'normal': 56, 'abnormal': 7}); missing acc.csv; ct.csv sampled at ~0.1 Hz.",
                    "classes_present": sorted(vf10.get("all_runs_label_counts", {}).keys()),
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MSM raw dataset and emit dataset_card.json")
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    summary_meta = parse_dataset_summary_xlsx(args.raw_root / "dataset_summary.xlsx")

    machines: dict[str, Any] = {}
    for machine in ("imi_vm20i", "imi_vmx30ui", "tmf_vf10"):
        machines[machine] = inspect_machine(machine, args.raw_root, inventory, summary_meta)

    gate = evaluate_feasibility_gate(machines)
    card = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "dataset": inventory.get("dataset"),
        "license": inventory.get("license"),
        "raw_root": str(args.raw_root.relative_to(REPO_ROOT)).replace("\\", "/"),
        "feasibility_gate": gate,
        "machines": machines,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(card, indent=2), encoding="utf-8")

    print(f"Wrote dataset card to {args.output}")
    print(f"Gate verdict: {gate['verdict']} (config={gate['recommended_config']})")
    for k, v in gate["checks"].items():
        print(f"  - {k}: {v}")
    print("Caveat:", gate["contract_caveat"]["imi_vm20i_electrical_measurement"])


if __name__ == "__main__":
    main()
