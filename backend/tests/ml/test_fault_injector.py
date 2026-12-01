"""Tests for ml.fault_injector: 7 fault types, determinism, cache, power-linked drop & gaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from ml.fault_injector import inject_fault_into_window, inject_fault_on_raw_window

from app.schemas import FailureType, FaultSpec, Modality
from app.services.faults import FaultService


def _sample_raw_window() -> tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame]:
    t_vib = np.arange(1000, dtype=np.float64) / 1000.0
    vib = np.column_stack(
        [
            40.0 * np.sin(2.0 * np.pi * 50.0 * t_vib),
            25.0 * np.cos(2.0 * np.pi * 110.0 * t_vib),
        ]
    )
    t_aco = np.arange(8000, dtype=np.float64) / 8000.0
    wavs = {
        ch: 0.2 * np.sin(2.0 * np.pi * (400 + 100 * idx) * t_aco)
        for idx, ch in enumerate(("s0", "s1", "s2"))
    }
    t_mtc = np.arange(0.0, 2.0, 0.15)
    mtc_df = pd.DataFrame(
        {
            "time": t_mtc,
            "watt": 1900.0 + 120.0 * np.sin(t_mtc),
            "Spindle_Speed": np.full_like(t_mtc, 6000.0),
            "Feed_Rate": np.full_like(t_mtc, 12.0),
            "S_Axis_Load": np.full_like(t_mtc, 24.0),
            "X_Axis_Load": np.full_like(t_mtc, 8.0),
            "Y_Axis_Load": np.full_like(t_mtc, 9.0),
            "Z_Axis_Load": np.full_like(t_mtc, 15.0),
            "smarms": np.full_like(t_mtc, 200.0),
            "smvrms": np.full_like(t_mtc, 0.02),
        }
    )
    return vib, wavs, mtc_df


def test_fault_injector_all_types_determinism_and_cache(tmp_path: Path) -> None:
    vib, wavs, mtc = _sample_raw_window()
    cache_dir = tmp_path / "cache"

    for f_type in (
        FailureType.DROPOUT,
        FailureType.INTERMITTENT,
        FailureType.NOISE,
        FailureType.DRIFT,
        FailureType.SATURATION,
        FailureType.FLATLINE,
        FailureType.STALE,
    ):
        spec = FaultSpec(
            modality=Modality.VIBRATION,
            type=f_type,
            severity=0.8,
            start_s=0.0,
            duration_s=2.0,
            seed=42,
        )
        res_first = inject_fault_on_raw_window(
            run_id="dataset16",
            window_id="w00001",
            t_start_s=0.0,
            t_end_s=1.0,
            spec=spec,
            vib_arr=vib,
            vib_sr_hz=1000.0,
            wav_channels=wavs,
            aco_sr_hz=8000.0,
            mtc_df=mtc,
            cache_dir=cache_dir,
        )
        assert res_first["cache_hit"] is False
        assert res_first["meta"]["is_injected_fault"] is True
        assert res_first["meta"]["injected_fault_type"] == f_type.value

        # Second call with same spec hits disk cache & returns identical values
        res_cached = inject_fault_on_raw_window(
            run_id="dataset16",
            window_id="w00001",
            t_start_s=0.0,
            t_end_s=1.0,
            spec=spec,
            vib_arr=vib,
            vib_sr_hz=1000.0,
            wav_channels=wavs,
            aco_sr_hz=8000.0,
            mtc_df=mtc,
            cache_dir=cache_dir,
        )
        assert res_cached["cache_hit"] is True
        assert res_cached["features"] == res_first["features"]

        # Uncached repeat returns identical features
        res_uncached = inject_fault_on_raw_window(
            run_id="dataset16",
            window_id="w00001",
            t_start_s=0.0,
            t_end_s=1.0,
            spec=spec,
            vib_arr=vib,
            vib_sr_hz=1000.0,
            wav_channels=wavs,
            aco_sr_hz=8000.0,
            mtc_df=mtc,
            cache_dir=None,
            use_cache=False,
        )
        assert res_uncached["features"] == res_first["features"]

    # Noise with different seed alters computed features
    n1 = inject_fault_on_raw_window(
        run_id="dataset16",
        window_id="w00001",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=FaultSpec(
            modality=Modality.VIBRATION,
            type=FailureType.NOISE,
            severity=0.8,
            start_s=0.0,
            seed=1,
        ),
        vib_arr=vib,
        vib_sr_hz=1000.0,
        wav_channels=wavs,
        aco_sr_hz=8000.0,
        mtc_df=mtc,
        use_cache=False,
    )
    n2 = inject_fault_on_raw_window(
        run_id="dataset16",
        window_id="w00001",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=FaultSpec(
            modality=Modality.VIBRATION,
            type=FailureType.NOISE,
            severity=0.8,
            start_s=0.0,
            seed=99,
        ),
        vib_arr=vib,
        vib_sr_hz=1000.0,
        wav_channels=wavs,
        aco_sr_hz=8000.0,
        mtc_df=mtc,
        use_cache=False,
    )
    assert n1["features"]["vib_acc0_rms"] != n2["features"]["vib_acc0_rms"]


def test_power_dropout_drops_power_linked_context_and_separates_natural_gap() -> None:
    vib, wavs, mtc = _sample_raw_window()

    # 1. Power dropout clears power AND power-linked context features
    drop_spec = FaultSpec(
        modality=Modality.POWER, type=FailureType.DROPOUT, severity=1.0, start_s=0.0, seed=42
    )
    res_drop = inject_fault_on_raw_window(
        run_id="dataset16",
        window_id="w00002",
        t_start_s=0.0,
        t_end_s=1.0,
        spec=drop_spec,
        vib_arr=vib,
        vib_sr_hz=1000.0,
        wav_channels=wavs,
        aco_sr_hz=8000.0,
        mtc_df=mtc,
        use_cache=False,
    )
    assert res_drop["meta"]["has_power"] is False
    assert res_drop["meta"]["is_injected_fault"] is True
    assert res_drop["features"]["pwr_watt_mean"] == 0.0
    assert res_drop["features"]["ctx_s_load_pct_mean"] == 0.0
    assert res_drop["features"]["ctx_sm_acc_rms_mean"] == 0.0
    assert "ctx_s_load_pct_mean" in res_drop["meta"]["dropped_columns"]
    # Unlinked CNC kinematics stay non-zero
    assert res_drop["features"]["ctx_spindle_rpm_mean"] == 6000.0

    # 2. Natural MTConnect gap without active fault is labeled natural_mtc_gap=True, NOT fault
    sparse_mtc = pd.DataFrame(
        {
            "time": [0.0, 2.5],
            "watt": [1950.0, 2000.0],
            "Spindle_Speed": [6000.0, 6000.0],
            "S_Axis_Load": [20.0, 22.0],
        }
    )
    none_spec = FaultSpec(
        modality=Modality.POWER, type=FailureType.NONE, severity=0.0, start_s=0.0, seed=42
    )
    res_gap = inject_fault_on_raw_window(
        run_id="dataset16",
        window_id="w00003",
        t_start_s=0.5,
        t_end_s=1.5,
        spec=none_spec,
        vib_arr=vib,
        vib_sr_hz=1000.0,
        wav_channels=wavs,
        aco_sr_hz=8000.0,
        mtc_df=sparse_mtc,
        use_cache=False,
    )
    assert res_gap["meta"]["natural_mtc_gap"] is True
    assert res_gap["meta"]["is_injected_fault"] is False
    assert res_gap["meta"]["injected_fault_type"] == "none"
    assert res_gap["meta"]["injected_missing_ratio"] == 0.0


def test_fault_service_resolves_ml_fault_injector() -> None:
    svc = FaultService()
    fid = svc.register_fault(
        FaultSpec(
            modality=Modality.VIBRATION,
            type=FailureType.FLATLINE,
            severity=1.0,
            start_s=0.0,
        ),
        run_id="dataset16",
    )
    payload = {
        "vibration": [1.0, 2.0, 3.0, 4.0],
        "acoustic": [40.0, 42.0],
        "power": [1800.0, 1810.0],
        "features": {},
        "meta": {"has_vibration": True},
    }
    out = svc.apply_to_window_payload(
        run_id="dataset16", window_id="w0", t_start_s=0.0, t_end_s=1.0, payload=payload
    )
    assert svc.injector_available is True
    assert out["vibration"] == [1.0, 1.0, 1.0, 1.0]
    assert out["meta"]["injected_fault_type"] == "flatline"
    assert callable(inject_fault_into_window)
    assert svc.clear_fault(fid) is True
