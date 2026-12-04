"""Sensor recovery handshake state machine: FAILED -> PROBATION -> RESTORING -> HEALTHY."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.schemas import FailureType, Modality, RecoveryPhase, RecoveryStatusItem

PROBATION_WINDOW_TARGET = 5
RESTORING_WEIGHT_SCHEDULE: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
DEFAULT_HEALTH_THRESHOLD = 0.55
DEFAULT_MAX_DRIFT_Z = 2.5

PHYSICAL_MODALITIES: tuple[Modality, ...] = (
    Modality.VIBRATION,
    Modality.ACOUSTIC,
    Modality.POWER,
)


@dataclass
class RecoveryCheckResult:
    """Result of evaluating a single window against probation/restoring admission rules."""

    passed: bool
    reliability: float
    failure_type: str
    drift_mean_z: float
    drift_slope_z: float
    reasons: list[str] = field(default_factory=list)


def evaluate_recovery_check(
    *,
    reliability: float,
    failure_type: str,
    signal_dna_features: dict[str, float] | None = None,
    health_threshold: float = DEFAULT_HEALTH_THRESHOLD,
    max_drift_mean_z: float = DEFAULT_MAX_DRIFT_Z,
    max_drift_slope_z: float = DEFAULT_MAX_DRIFT_Z,
) -> RecoveryCheckResult:
    """Validate health threshold + fault-type absence + explicit drift bounds."""
    feats = signal_dna_features or {}
    rel = float(reliability)
    drift_mean = float(feats.get("drift_mean_z", 0.0))
    drift_slope = float(feats.get("drift_slope_z", 0.0))
    reasons: list[str] = []

    if rel < health_threshold:
        reasons.append(f"reliability {rel:.3f} < threshold {health_threshold:.3f}")
    if str(failure_type) != FailureType.NONE.value:
        reasons.append(f"detected fault_type={failure_type}")
    if abs(drift_mean) > max_drift_mean_z:
        reasons.append(f"|drift_mean_z| {abs(drift_mean):.2f} > {max_drift_mean_z:.2f}")
    if abs(drift_slope) > max_drift_slope_z:
        reasons.append(f"|drift_slope_z| {abs(drift_slope):.2f} > {max_drift_slope_z:.2f}")

    return RecoveryCheckResult(
        passed=(len(reasons) == 0),
        reliability=rel,
        failure_type=str(failure_type),
        drift_mean_z=drift_mean,
        drift_slope_z=drift_slope,
        reasons=reasons,
    )


@dataclass
class ModalityRecoveryTracker:
    """Per-modality recovery handshake state machine with rollback safety."""

    modality: Modality
    probation_target: int = PROBATION_WINDOW_TARGET
    restoring_schedule: Sequence[float] = RESTORING_WEIGHT_SCHEDULE
    health_threshold: float = DEFAULT_HEALTH_THRESHOLD
    max_drift_mean_z: float = DEFAULT_MAX_DRIFT_Z
    max_drift_slope_z: float = DEFAULT_MAX_DRIFT_Z

    phase: RecoveryPhase = RecoveryPhase.HEALTHY
    probation_streak: int = 0
    restoring_step: int = 0
    weight_multiplier: float = 1.0
    rollback_count: int = 0
    ghost_error: float | None = None
    last_transition_ms: float | None = None
    _reconnect_started_perf: float | None = None
    windows_since_reconnect: int = 0
    last_reason: str = "Nominal"

    def mark_failed(self, *, reason: str = "Sensor failed") -> None:
        """Transition modality into FAILED with zero fusion weight."""
        self.phase = RecoveryPhase.FAILED
        self.probation_streak = 0
        self.restoring_step = 0
        self.weight_multiplier = 0.0
        self.last_reason = reason

    def start_reconnect(self) -> RecoveryPhase:
        """Initiate recovery handshake (FAILED -> PROBATION)."""
        self._reconnect_started_perf = time.perf_counter()
        self.windows_since_reconnect = 0
        self.probation_streak = 0
        self.restoring_step = 0
        self.weight_multiplier = 0.0
        self.phase = RecoveryPhase.PROBATION
        self.last_reason = f"Probation started (0/{self.probation_target} clean windows)"
        return self.phase

    def step(
        self,
        *,
        reliability: float,
        failure_type: str,
        signal_dna_features: dict[str, float] | None = None,
        ghost_error: float | None = None,
    ) -> dict[str, object]:
        """Advance state machine by one window and return transition metadata."""
        t0 = time.perf_counter()
        if ghost_error is not None:
            self.ghost_error = float(ghost_error)

        check = evaluate_recovery_check(
            reliability=reliability,
            failure_type=failure_type,
            signal_dna_features=signal_dna_features,
            health_threshold=self.health_threshold,
            max_drift_mean_z=self.max_drift_mean_z,
            max_drift_slope_z=self.max_drift_slope_z,
        )
        prev_phase = self.phase
        rolled_back = False

        if self.phase == RecoveryPhase.HEALTHY:
            if not check.passed:
                self.mark_failed(reason="; ".join(check.reasons))
            else:
                self.weight_multiplier = 1.0

        elif self.phase == RecoveryPhase.FAILED:
            self.weight_multiplier = 0.0

        elif self.phase == RecoveryPhase.PROBATION:
            self.windows_since_reconnect += 1
            if not check.passed:
                self.rollback_count += 1
                rolled_back = True
                self.mark_failed(reason=f"Probation rollback: {'; '.join(check.reasons)}")
            else:
                self.probation_streak += 1
                if self.probation_streak >= self.probation_target:
                    self.phase = RecoveryPhase.RESTORING
                    self.restoring_step = 1
                    self.weight_multiplier = float(self.restoring_schedule[0])
                    self.last_reason = (
                        f"Probation passed ({self.probation_target}/{self.probation_target}); "
                        f"restoring weight {self.weight_multiplier:.2f}"
                    )
                else:
                    self.weight_multiplier = 0.0
                    self.last_reason = (
                        f"Probation check passed ({self.probation_streak}/{self.probation_target})"
                    )

        elif self.phase == RecoveryPhase.RESTORING:
            self.windows_since_reconnect += 1
            if not check.passed:
                self.rollback_count += 1
                rolled_back = True
                self.mark_failed(reason=f"Restoring rollback: {'; '.join(check.reasons)}")
            else:
                if self.restoring_step < len(self.restoring_schedule):
                    self.weight_multiplier = float(self.restoring_schedule[self.restoring_step])
                    self.restoring_step += 1
                    if (
                        self.restoring_step >= len(self.restoring_schedule)
                        and self.weight_multiplier >= 1.0 - 1e-9
                    ):
                        self.last_reason = "Restoring ramp at 1.00; ready for HEALTHY"
                    else:
                        self.last_reason = f"Restoring weight ramp {self.weight_multiplier:.2f}"
                else:
                    self.phase = RecoveryPhase.HEALTHY
                    self.weight_multiplier = 1.0
                    self.probation_streak = 0
                    self.restoring_step = 0
                    if self._reconnect_started_perf is not None:
                        self.last_transition_ms = round(
                            (time.perf_counter() - self._reconnect_started_perf) * 1000.0, 3
                        )
                    self.last_reason = "Recovery complete -> HEALTHY"

        step_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "modality": self.modality.value,
            "previous_phase": prev_phase.value,
            "phase": self.phase.value,
            "weight_multiplier": float(self.weight_multiplier),
            "probation_streak": int(self.probation_streak),
            "restoring_step": int(self.restoring_step),
            "rolled_back": rolled_back,
            "rollback_count": int(self.rollback_count),
            "check_passed": check.passed,
            "reason": self.last_reason,
            "step_latency_ms": step_ms,
        }

    def status_item(self) -> RecoveryStatusItem:
        return RecoveryStatusItem(
            modality=self.modality,
            recovery_phase=self.phase,
            ghost_error=self.ghost_error,
        )


class RecoveryStateMachine:
    """Multi-modality recovery coordinator tracking weight multipliers and latency."""

    def __init__(
        self,
        *,
        probation_target: int = PROBATION_WINDOW_TARGET,
        health_threshold: float = DEFAULT_HEALTH_THRESHOLD,
        max_drift_mean_z: float = DEFAULT_MAX_DRIFT_Z,
        max_drift_slope_z: float = DEFAULT_MAX_DRIFT_Z,
    ) -> None:
        self._trackers: dict[Modality, ModalityRecoveryTracker] = {
            mod: ModalityRecoveryTracker(
                modality=mod,
                probation_target=probation_target,
                health_threshold=health_threshold,
                max_drift_mean_z=max_drift_mean_z,
                max_drift_slope_z=max_drift_slope_z,
            )
            for mod in PHYSICAL_MODALITIES
        }

    def tracker(self, modality: Modality | str) -> ModalityRecoveryTracker:
        mod = modality if isinstance(modality, Modality) else Modality(str(modality))
        return self._trackers[mod]

    def mark_failed(self, modality: Modality | str, *, reason: str = "Injected fault") -> None:
        self.tracker(modality).mark_failed(reason=reason)

    def start_reconnect(self, modality: Modality | str) -> RecoveryPhase:
        return self.tracker(modality).start_reconnect()

    def step_modality(
        self,
        modality: Modality | str,
        *,
        reliability: float,
        failure_type: str,
        signal_dna_features: dict[str, float] | None = None,
        ghost_error: float | None = None,
    ) -> dict[str, object]:
        return self.tracker(modality).step(
            reliability=reliability,
            failure_type=failure_type,
            signal_dna_features=signal_dna_features,
            ghost_error=ghost_error,
        )

    def multipliers(self) -> dict[str, float]:
        return {
            mod.value: float(self._trackers[mod].weight_multiplier) for mod in PHYSICAL_MODALITIES
        }

    def phases(self) -> dict[str, RecoveryPhase]:
        return {mod.value: self._trackers[mod].phase for mod in PHYSICAL_MODALITIES}

    def status_items(self) -> list[RecoveryStatusItem]:
        return [self._trackers[mod].status_item() for mod in PHYSICAL_MODALITIES]
