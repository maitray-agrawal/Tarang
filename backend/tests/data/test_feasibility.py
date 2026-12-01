"""Feasibility gate and real local MSM dataset checks (skipped in CI without raw data)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_CARD_PATH = REPO_ROOT / "data" / "processed" / "dataset_card.json"
SPLITS_PATH = REPO_ROOT / "data" / "processed" / "splits.json"
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "features_imi_vm20i.parquet"


def test_real_dataset_card_feasibility_if_present() -> None:
    if not DATASET_CARD_PATH.exists():
        pytest.skip(f"Local raw data card not generated yet: {DATASET_CARD_PATH}")

    card = json.loads(DATASET_CARD_PATH.read_text(encoding="utf-8"))
    gate = card["feasibility_gate"]
    assert gate["recommended_config"] == "imi_vm20i"
    assert gate["verdict"] == "PASS"
    assert gate["checks"]["usable_runs_ge_8"]["passed"] is True
    assert gate["checks"]["all_3_classes_represented"]["passed"] is True
    assert gate["checks"]["physical_measurements_ge_3"]["passed"] is True
    assert gate["checks"]["time_coverage_ge_90pct"]["passed"] is True
    assert gate["contract_caveat"]["imi_vm20i_current_amperes_present"] is False


def test_real_splits_and_parquet_if_present() -> None:
    if not SPLITS_PATH.exists() or not FEATURES_PATH.exists():
        pytest.skip("Local processed splits/features not generated yet.")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    run_sets = {k: {e["run_id"] for e in v} for k, v in splits["splits"].items()}
    assert not (run_sets["train"] & run_sets["val"])
    assert not (run_sets["train"] & run_sets["test"])
    assert not (run_sets["val"] & run_sets["test"])

    df = pd.read_parquet(FEATURES_PATH)
    assert len(df) > 100
    assert {"normal", "abnormal", "defective_tool"}.issubset(set(df["label"].unique()))
    assert not bool(df["has_current"].any())
    assert (df["electrical_power_unit"] == "WATT").all()
