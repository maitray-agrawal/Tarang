"""Verification tests for DEV E1-E7 ExperimentResult JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from app.schemas import ExperimentResult

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = REPO_ROOT / "ml" / "results" / "experiments"


def test_e1_to_e7_experiment_result_json_validate_against_contract() -> None:
    for sc in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
        path = EXP_DIR / f"{sc}.json"
        assert path.exists(), f"Missing experiment artifact: {path}"
        parsed = ExperimentResult.model_validate_json(path.read_text(encoding="utf-8"))
        assert parsed.id == sc
        assert parsed.seeds == 5
        assert parsed.config_hash == "681844e57e2bbae0"
        methods = {r.method for r in parsed.rows}
        assert {"UniformRandomNull", "StratifiedRandomNull", "MajorityNull"}.issubset(methods)
        if sc in ("E1", "E2", "E3", "E4", "E5"):
            assert {"B1_acoustic", "B4_mask_aware", "TARANG"}.issubset(methods)
            assert len(parsed.risk_coverage) >= 2


def test_e5_degrades_both_vibration_and_acoustic_without_leaking_test_runs() -> None:
    e5 = json.loads((EXP_DIR / "E5.json").read_text(encoding="utf-8"))
    e1 = json.loads((EXP_DIR / "E1.json").read_text(encoding="utf-8"))
    assert "vibration" in e5["name"].lower() and "acoustic" in e5["name"].lower()
    tarang_e5 = next(r for r in e5["rows"] if r["method"] == "TARANG")
    tarang_e1 = next(r for r in e1["rows"] if r["method"] == "TARANG")
    assert tarang_e1["coverage"]["mean"] > 0.80
    assert tarang_e5["coverage"]["mean"] < 0.05  # Rule (a): <2 healthy modalities -> abstains in E5
