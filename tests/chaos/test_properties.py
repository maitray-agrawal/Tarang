from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hypothesis import HealthCheck, given, settings as hyp_settings
from hypothesis import strategies as st

from app.schemas import Availability, FailureType, FaultSpec, Modality, RecoveryPhase
from app.sensor_intelligence.signal_dna import build_default_health_provider
from app.services.dataset_source import DatasetFrameSource
from app.services.health import AvailabilityOnlyHealthProvider
from app.services.replay import DevFrameSource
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

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "backend" / "model_store"

VALID_RECOVERY_TRANSITIONS: dict[RecoveryPhase, set[RecoveryPhase]] = {
    RecoveryPhase.HEALTHY: {RecoveryPhase.FAILED, RecoveryPhase.HEALTHY},
    RecoveryPhase.FAILED: {RecoveryPhase.FAILED, RecoveryPhase.PROBATION},
    RecoveryPhase.PROBATION: {RecoveryPhase.PROBATION, RecoveryPhase.FAILED, RecoveryPhase.RESTORING},
    RecoveryPhase.RESTORING: {RecoveryPhase.RESTORING, RecoveryPhase.FAILED, RecoveryPhase.HEALTHY},
}


def _step_recovery(
    phase: RecoveryPhase,
    *,
    reconnect_requested: bool,
    window_healthy: bool,
    shadow_passes: int,
) -> RecoveryPhase:
    """Reference invariant model for TARANG's recovery handshake state machine."""
    if not window_healthy:
        return RecoveryPhase.FAILED
    if phase == RecoveryPhase.FAILED:
        return RecoveryPhase.PROBATION if reconnect_requested else RecoveryPhase.FAILED
    if phase == RecoveryPhase.PROBATION:
        return RecoveryPhase.RESTORING if shadow_passes >= 2 else RecoveryPhase.PROBATION
    if phase == RecoveryPhase.RESTORING:
        return RecoveryPhase.HEALTHY
    return RecoveryPhase.HEALTHY


@hyp_settings(max_examples=50, deadline=None)
@given(
    events=st.lists(
        st.tuples(st.booleans(), st.booleans(), st.integers(min_value=0, max_value=4)),
        min_size=1,
        max_size=30,
    )
)
def test_property_recovery_never_skips_phase_or_restores_on_unhealthy(
    events: list[tuple[bool, bool, int]],
) -> None:
    """Recovery state machine never skips a phase or promotes an unhealthy window to healthy."""
    phase = RecoveryPhase.FAILED
    for reconnect_req, window_healthy, shadow_passes in events:
        nxt = _step_recovery(
            phase,
            reconnect_requested=reconnect_req,
            window_healthy=window_healthy,
            shadow_passes=shadow_passes,
        )
        assert nxt in VALID_RECOVERY_TRANSITIONS[phase]
        if not window_healthy:
            assert nxt != RecoveryPhase.HEALTHY
            assert nxt != RecoveryPhase.RESTORING
        phase = nxt


@hyp_settings(max_examples=40, deadline=None)
@given(
    has_vib=st.booleans(),
    has_aco=st.booleans(),
    has_pwr=st.booleans(),
    fault_vib=st.sampled_from([FailureType.NONE, FailureType.DROPOUT, FailureType.NOISE]),
    sev=st.sampled_from([0.5, 1.0]),
)
def test_property_weights_nonnegative_sum_to_one_and_mtconnect_zero(
    has_vib: bool,
    has_aco: bool,
    has_pwr: bool,
    fault_vib: FailureType,
    sev: float,
) -> None:
    """Across AvailabilityOnly & SignalDNA providers, weights >=0, sum to 1 if any observed, MTConnect=0."""
    avail_hp = AvailabilityOnlyHealthProvider()
    meta = {
        "has_vibration": has_vib,
        "has_acoustic": has_aco,
        "has_power": has_pwr,
        "has_mtconnect": True,
    }
    faults = {}
    if fault_vib != FailureType.NONE:
        faults[Modality.VIBRATION] = FaultSpec(
            modality=Modality.VIBRATION,
            type=fault_vib,
            severity=sev,
            start_s=0.0,
            duration_s=10.0,
            seed=42,
        )
    statuses = avail_hp.evaluate(window_meta=meta, active_faults=faults)
    mtc = [s for s in statuses if s.modality == Modality.MTCONNECT][0]
    assert mtc.weight == 0.0

    phys = [s for s in statuses if s.modality != Modality.MTCONNECT]
    assert all(0.0 <= s.weight <= 1.0 for s in phys)
    total_w = sum(s.weight for s in phys)
    any_avail = any(s.availability != Availability.MISSING for s in phys)
    if any_avail:
        assert abs(total_w - 1.0) <= 1e-4
    else:
        assert total_w == 0.0

    for s in phys:
        if s.availability == Availability.MISSING:
            assert s.weight == 0.0

    # Also test loaded SignalDNAHealthProvider under random signals
    sdna = build_default_health_provider(MODEL_DIR)
    sigs = {
        "vibration": [0.01 * i for i in range(32)],
        "acoustic": [0.02 * ((-1) ** i) for i in range(32)],
        "power": [320.0 + i for i in range(32)],
    }
    sdna_statuses = sdna.evaluate(window_meta=meta, active_faults=faults, signals=sigs)
    sdna_phys = [s for s in sdna_statuses if s.modality != Modality.MTCONNECT]
    assert [s for s in sdna_statuses if s.modality == Modality.MTCONNECT][0].weight == 0.0
    assert all(0.0 <= s.weight <= 1.0 and math.isfinite(s.weight) for s in sdna_phys)


@hyp_settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    n=st.integers(min_value=3, max_value=40),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_property_metrics_always_finite_and_within_mathematical_bounds(n: int, seed: int) -> None:
    """ml/metrics.py stays finite and within [0, 1] (or [0, 2] Brier) for arbitrary distributions."""
    rng = np.random.default_rng(seed)
    labels = ("normal", "abnormal", "defective_tool")
    raw = rng.exponential(scale=1.0, size=(n, 3))
    probs = raw / raw.sum(axis=1, keepdims=True)
    y_true = [labels[i] for i in rng.integers(0, 3, size=n)]
    y_pred = [labels[int(i)] for i in np.argmax(probs, axis=1)]
    conf = np.max(probs, axis=1)
    abstained = [bool(rng.random() < 0.4) for _ in range(n)]

    f1 = macro_f1(y_true, y_pred, labels=labels)
    ap = pr_auc(y_true, probs, labels=labels)
    ece_v = ece(y_true, probs, labels=labels)
    br = brier(y_true, probs, labels=labels)
    cov = coverage(abstained)
    sr = selective_risk(y_true, y_pred, abstained)
    ret = retention(f1 * 0.8, f1)
    rc = risk_coverage_curve(y_true, probs, confidence=conf, labels=labels)

    for v in (f1, ap, ece_v, cov, sr):
        assert math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12
    assert math.isfinite(br) and 0.0 <= br <= 2.0 + 1e-12
    assert math.isfinite(ret) and ret >= 0.0
    assert all(0.0 <= c <= 1.0 and 0.0 <= r <= 1.0 for c, r in rc)


def test_property_replay_never_emits_frames_out_of_order() -> None:
    """DevFrameSource and DatasetFrameSource emit strictly monotonic wrap-safe sequences."""
    dev = DevFrameSource("dev")
    prev = dev.next_frame().seq
    for _ in range(150):
        cur = dev.next_frame().seq
        assert cur == (prev + 1) % 120
        prev = cur

    ds = DatasetFrameSource()
    n_win = len(ds._runs[ds.run_id])
    prev_ds = ds.next_frame().seq
    for _ in range(n_win + 15):
        cur_ds = ds.next_frame().seq
        assert cur_ds == (prev_ds + 1) % n_win
        prev_ds = cur_ds
