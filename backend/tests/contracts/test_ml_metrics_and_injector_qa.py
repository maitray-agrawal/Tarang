"""QA hand-computed metric checks, edge cases, and fault-injector determinism tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.fault_injector import inject_fault_on_raw_window  # noqa: E402
from ml.metrics import (  # noqa: E402
    brier,
    coverage,
    ece,
    macro_f1,
    pr_auc,
    retention,
    risk_coverage_curve,
    selective_risk,
)

from app.schemas import FailureType, FaultSpec, Modality  # noqa: E402


def test_qa_hand_computed_metrics_and_edge_cases() -> None:
    """Verify exact numerical boundaries for ECE(15 bins), Brier, Macro-F1, PR-AUC & risk."""
    # Case 1: All-wrong max confidence (0.90) -> ECE = 0.90
    y_true = ["normal", "abnormal"]
    p_wrong = np.array([[0.05, 0.90, 0.05], [0.90, 0.05, 0.05]])
    assert ece(y_true, p_wrong, n_bins=15) == pytest.approx(0.90, abs=1e-6)

    # Case 2: All-perfect [1,0,0] / [0,1,0] at 1.0 boundary (bin 14) -> ECE=0, Brier=0
    p_perf = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert ece(y_true, p_perf, n_bins=15) == pytest.approx(0.0, abs=1e-6)
    assert brier(y_true, p_perf) == pytest.approx(0.0, abs=1e-6)

    # Case 3: Worst-case Brier (confident 1.0 on wrong class -> (0-1)^2 + (1-0)^2 = 2.0)
    p_worst = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    assert brier(y_true, p_worst) == pytest.approx(2.0, abs=1e-6)

    # Case 4: Uniform 3-class probs [1/3, 1/3, 1/3] -> Brier = (2/3)^2 + 2*(1/3)^2 = 6/9 = 2/3
    p_unif = np.full((3, 3), 1.0 / 3.0)
    assert brier(["normal", "abnormal", "defective_tool"], p_unif) == pytest.approx(
        2.0 / 3.0, abs=1e-6
    )

    # Case 5: Zero coverage & single-class macro_f1/pr_auc edge cases
    assert coverage([True, True, True]) == 0.0
    assert (
        selective_risk(
            ["normal", "abnormal", "normal"],
            ["abnormal", "normal", "normal"],
            [True, True, True],
        )
        == 0.0
    )
    assert macro_f1(["normal", "normal"], ["normal", "normal"]) == 1.0
    assert pr_auc(["normal", "normal"], np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]])) == 1.0
    assert retention(0.5, 0.0) == 0.0

    # Risk-coverage curve monotonic non-increasing check on sorted confidence fixture
    curve = risk_coverage_curve(
        ["normal", "abnormal", "defective_tool", "normal"],
        np.array(
            [
                [0.95, 0.03, 0.02],
                [0.10, 0.85, 0.05],
                [0.10, 0.10, 0.80],
                [0.35, 0.45, 0.20],
            ]
        ),
    )
    assert curve[0] == (0.25, 0.0)
    assert curve[-1] == (1.0, 0.25)


def test_qa_fault_injector_determinism_and_power_linked_drop(tmp_path: Path) -> None:
    t = np.arange(500, dtype=np.float64) / 500.0
    vib = np.column_stack([20.0 * np.sin(2 * np.pi * 25 * t), 15.0 * np.cos(2 * np.pi * 40 * t)])
    wav = {"s0": 0.1 * np.sin(2 * np.pi * 300 * t), "s1": 0.1 * t, "s2": 0.1 * t}
    mtc = pd.DataFrame(
        {
            "time": np.linspace(0.0, 1.0, 7),
            "watt": np.full(7, 2100.0),
            "S_Axis_Load": np.full(7, 30.0),
            "X_Axis_Load": np.full(7, 10.0),
            "Y_Axis_Load": np.full(7, 10.0),
            "Z_Axis_Load": np.full(7, 12.0),
            "smarms": np.full(7, 180.0),
            "smvrms": np.full(7, 0.03),
            "Spindle_Speed": np.full(7, 6000.0),
        }
    )

    spec_noise = FaultSpec(
        modality=Modality.ACOUSTIC, type=FailureType.NOISE, severity=0.6, start_s=0.0, seed=77
    )
    r1 = inject_fault_on_raw_window(
        run_id="qa_run",
        window_id="w0",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=spec_noise,
        vib_arr=vib,
        vib_sr_hz=500.0,
        wav_channels=wav,
        aco_sr_hz=500.0,
        mtc_df=mtc,
        cache_dir=tmp_path,
    )
    r2 = inject_fault_on_raw_window(
        run_id="qa_run",
        window_id="w0",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=spec_noise,
        vib_arr=vib,
        vib_sr_hz=500.0,
        wav_channels=wav,
        aco_sr_hz=500.0,
        mtc_df=mtc,
        cache_dir=tmp_path,
    )
    assert r1["cache_hit"] is False
    assert r2["cache_hit"] is True
    assert r1["features"] == r2["features"]

    # Dropping power drops power + ALL power_linked context columns
    spec_drop = FaultSpec(
        modality=Modality.POWER, type=FailureType.DROPOUT, severity=1.0, start_s=0.0, seed=77
    )
    r_drop = inject_fault_on_raw_window(
        run_id="qa_run",
        window_id="w1",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=spec_drop,
        vib_arr=vib,
        vib_sr_hz=500.0,
        wav_channels=wav,
        aco_sr_hz=500.0,
        mtc_df=mtc,
        use_cache=False,
    )
    assert r_drop["features"]["pwr_watt_mean"] == 0.0
    assert r_drop["features"]["ctx_s_load_pct_mean"] == 0.0
    assert r_drop["features"]["ctx_x_load_pct_mean"] == 0.0
    assert r_drop["features"]["ctx_sm_acc_rms_mean"] == 0.0
    assert r_drop["features"]["ctx_spindle_rpm_mean"] == 6000.0
