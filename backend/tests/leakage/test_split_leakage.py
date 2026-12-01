from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

SPLIT_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "processed" / "split_manifest.json"
)


def assert_disjoint_run_splits(manifest: dict[str, Any]) -> None:
    """Assert zero run_id overlap across train/val/test splits."""
    splits = manifest.get("splits", manifest)
    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        entries = splits.get(split_name, [])
        for entry in entries:
            run_id = entry["run_id"] if isinstance(entry, dict) else str(entry)
            if run_id in seen and seen[run_id] != split_name:
                raise AssertionError(
                    f"Run-level leakage detected: run_id={run_id!r} "
                    f"appears in both {seen[run_id]!r} and {split_name!r}."
                )
            seen[run_id] = split_name


def test_split_manifest_has_no_run_leakage() -> None:
    """Validate real processed split_manifest.json when D1-DATA has generated it."""
    if not SPLIT_MANIFEST_PATH.exists():
        pytest.skip(f"D1-DATA gated: {SPLIT_MANIFEST_PATH} not yet generated.")

    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert_disjoint_run_splits(manifest)


def test_leakage_guard_passes_disjoint_runs() -> None:
    """Verify disjoint train/val/test run_ids pass leakage assertion."""
    manifest = {
        "splits": {
            "train": [{"run_id": "r01"}, {"run_id": "r02"}],
            "val": [{"run_id": "r03"}],
            "test": [{"run_id": "r04"}],
        }
    }
    assert_disjoint_run_splits(manifest)


def test_leakage_guard_catches_overlapping_runs() -> None:
    """Verify overlapping run_id across splits raises AssertionError."""
    leaky = {
        "splits": {
            "train": [{"run_id": "r01"}, {"run_id": "r02"}],
            "val": [{"run_id": "r02"}],
            "test": [{"run_id": "r03"}],
        }
    }
    with pytest.raises(AssertionError, match="Run-level leakage detected"):
        assert_disjoint_run_splits(leaky)
