"""Verification tests for the precomputed DEV demo FAULT BANK."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
BANK_PATH = REPO_ROOT / "backend" / "demo_data" / "fault_bank.parquet"
GROUPS_PATH = REPO_ROOT / "backend" / "demo_data" / "feature_groups.json"


def test_fault_bank_schema_size_and_hygiene() -> None:
    assert BANK_PATH.exists(), f"Missing fault_bank.parquet at {BANK_PATH}"
    size_bytes = BANK_PATH.stat().st_size
    assert size_bytes < 6 * 1024 * 1024, f"fault_bank.parquet too large: {size_bytes} bytes"

    df = pd.read_parquet(BANK_PATH)
    # 8 presets x 2 severities x 181 demo windows = 2896 rows
    assert len(df) == 2896
    runs = set(df["run_id"].astype(str))
    assert runs == {"dataset16", "dataset17", "dataset3"}
    assert not (runs & {"dataset4", "dataset5"})

    groups = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    model_cols = [
        c
        for c, g in groups["column_to_group"].items()
        if g in {"vibration", "acoustic", "power", "context"}
    ]
    assert len(model_cols) == 147
    for c in model_cols:
        assert c in df.columns
    assert np.all(np.isfinite(df[model_cols].to_numpy(dtype=np.float64)))

    # 32-point signals & Signal DNA health features present
    for sig_col in ("vibration_json", "acoustic_json", "power_json"):
        sample_vec = json.loads(df[sig_col].iloc[0])
        assert isinstance(sample_vec, list) and len(sample_vec) == 32
    for tag in ("vib", "aco", "pwr"):
        assert f"sdna_{tag}_reliability" in df.columns
        assert f"sdna_{tag}_missing_ratio" in df.columns


def test_fault_bank_reliability_falls_with_severity_for_every_preset() -> None:
    df = pd.read_parquet(BANK_PATH)
    presets = [
        ("noise_acoustic", "aco"),
        ("drop_vibration", "vib"),
        ("drop_acoustic", "aco"),
        ("drop_power", "pwr"),
        ("drift_vibration", "vib"),
        ("saturation_vibration", "vib"),
        ("intermittent_power", "pwr"),
        ("stale_power", "pwr"),
    ]
    assert list(df["preset"].drop_duplicates()) == [p for p, _ in presets]

    for preset_name, tag in presets:
        sub = df[df["preset"] == preset_name]
        assert set(sub["severity"].tolist()) == {0.5, 1.0}
        clean_mean = float(sub[sub["severity"] == 0.5]["clean_target_reliability"].mean())
        sev05_mean = float(sub[sub["severity"] == 0.5][f"sdna_{tag}_reliability"].mean())
        sev10_mean = float(sub[sub["severity"] == 1.0][f"sdna_{tag}_reliability"].mean())
        assert clean_mean > sev05_mean, (
            f"{preset_name}: expected clean {clean_mean:.4f} > sev=0.5 {sev05_mean:.4f}"
        )
        assert sev10_mean <= sev05_mean + 1e-9, (
            f"{preset_name}: expected sev=1.0 {sev10_mean:.4f} <= sev=0.5 {sev05_mean:.4f}"
        )
