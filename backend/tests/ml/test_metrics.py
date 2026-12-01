"""Unit tests for ml.metrics including exact edge cases and 15-bin ECE verification."""

from __future__ import annotations

import numpy as np
import pytest
from ml.metrics import (
    brier,
    coverage,
    ece,
    macro_f1,
    pr_auc,
    retention,
    risk_coverage_curve,
    selective_risk,
)


def test_macro_f1_and_pr_auc_exact() -> None:
    y_true = ["normal", "normal", "abnormal", "defective_tool"]
    y_pred = ["normal", "abnormal", "abnormal", "defective_tool"]
    # Class F1: normal=2*1/(2*1+0+1)=2/3, abnormal=2*1/(2*1+1+0)=2/3, defective_tool=1.0
    expected_f1 = (2 / 3 + 2 / 3 + 1.0) / 3.0
    assert macro_f1(y_true, y_pred) == pytest.approx(expected_f1, abs=1e-6)
    assert macro_f1([], []) == 0.0

    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.15, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
        ]
    )
    assert pr_auc(y_true, probs) == pytest.approx(1.0, abs=1e-6)
    assert pr_auc([], np.zeros((0, 3))) == 0.0


def test_ece_15_bins_and_brier_hand_computed() -> None:
    # Sample 0: normal, conf=0.80 (correct) -> bin 11 (11/15..12/15]
    # Sample 1: predicted normal conf=0.80, actual abnormal (incorrect) -> bin 11
    # Bin 11 count=2: acc=0.5, conf=0.8 -> gap=0.3
    y_true = ["normal", "abnormal"]
    probs = np.array([[0.8, 0.15, 0.05], [0.8, 0.15, 0.05]])
    val, bins = ece(y_true, probs, n_bins=15, return_bins=True)
    assert len(bins) == 15
    assert val == pytest.approx(0.3, abs=1e-6)

    # Brier: s0 = (0.8-1)^2 + 0.15^2 + 0.05^2 = 0.04 + 0.0225 + 0.0025 = 0.065
    #        s1 = 0.8^2 + (0.15-1)^2 + 0.05^2 = 0.64 + 0.7225 + 0.0025 = 1.365
    assert brier(y_true, probs) == pytest.approx((0.065 + 1.365) / 2.0, abs=1e-6)


def test_selective_prediction_metrics_and_curve() -> None:
    y_true = ["normal", "abnormal", "defective_tool", "normal"]
    y_pred = ["normal", "normal", "defective_tool", "abnormal"]
    abstained = [False, True, False, True]

    assert coverage(abstained) == pytest.approx(0.5)
    assert selective_risk(y_true, y_pred, abstained) == pytest.approx(0.0)
    assert coverage([True, True]) == 0.0
    assert selective_risk(["normal", "abnormal"], ["abnormal", "normal"], [True, True]) == 0.0
    assert retention(0.75, 0.90) == pytest.approx(0.75 / 0.90)
    assert retention(0.5, 0.0) == 0.0

    probs = np.array(
        [
            [0.95, 0.03, 0.02],
            [0.55, 0.40, 0.05],
            [0.05, 0.05, 0.90],
            [0.20, 0.50, 0.30],
        ]
    )
    curve = risk_coverage_curve(y_true, probs)
    assert curve[-1][0] == pytest.approx(1.0)
    assert curve[0][1] <= curve[-1][1]
