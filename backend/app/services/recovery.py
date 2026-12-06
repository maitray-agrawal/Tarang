"""Session-isolated recovery handshake manager wrapping ml-eng RecoveryStateMachine."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any, Protocol

from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    FailureType,
    Modality,
    ModalityStatus,
    RecoveryPhase,
    RecoveryStatusItem,
    SystemEvent,
)
from app.sensor_intelligence.recovery import (
    DEFAULT_HEALTH_THRESHOLD,
    PHYSICAL_MODALITIES,
    RecoveryStateMachine,
    evaluate_recovery_check,
)
from app.services.faults import FaultService


class RecoveryManagerProtocol(Protocol):
    """Interface decoupling recovery API routes & replay loop from RecoveryStateMachine."""

    def start_reconnect(self, modality: Modality | str) -> RecoveryPhase: ...

    def step_modality(
        self,
        modality: Modality | str,
        *,
        reliability: float,
        failure_type: str,
        signal_dna_features: dict[str, float] | None = None,
        ghost_error: float | None = None,
    ) -> dict[str, object]: ...

    def mark_failed(self, modality: Modality | str, *, reason: str = "Sensor failed") -> None: ...

    def multipliers(self) -> dict[Modality, float]: ...

    def status_items(self) -> list[RecoveryStatusItem]: ...


class RecoveryStatusEntry(RecoveryStatusItem):
    """Recovery status response entry carrying transition latency once HEALTHY."""

    latency_ms: float | None = None


class RecoveryService:
    """Thread-safe per-session orchestrator over `RecoveryStateMachine`."""

    def __init__(
        self,
        *,
        session_id: str = "default",
        state_machine: RecoveryManagerProtocol | None = None,
    ) -> None:
        self._session_id = session_id
        self._lock = threading.RLock()
        self._machine: RecoveryManagerProtocol = state_machine or RecoveryStateMachine()
        self._pending_events: list[SystemEvent] = []

    def clone_for_session(self, session_id: str) -> RecoveryService:
        """Create an isolated RecoveryService with independent state machine."""
        return RecoveryService(session_id=session_id)

    def reconnect(
        self,
        modality: Modality,
        *,
        fault_service: FaultService | None = None,
    ) -> RecoveryPhase:
        """Initiate recovery handshake (`FAILED -> PROBATION`) for a physical modality."""
        if modality == Modality.MTCONNECT:
            raise ValueError(
                "MTConnect provides contextual metadata and cannot enter sensor recovery."
            )
        if fault_service is not None:
            fault_service.clear_modality_faults(modality)

        with self._lock:
            phase = self._machine.start_reconnect(modality)
            self._pending_events.append(
                SystemEvent(
                    ts=datetime.now(UTC),
                    level=EventLevel.INFO,
                    modality=modality,
                    message=f"{modality.value.capitalize()} reconnect initiated -> {phase.value}",
                    kind=EventKind.RECOVERY,
                )
            )
            return phase

    def reset_modality(self, modality: Modality) -> None:
        """Restore a modality back to HEALTHY after explicit fault deletion."""
        if modality not in PHYSICAL_MODALITIES:
            return
        with self._lock:
            tracker = self._machine.tracker(modality)  # type: ignore[attr-defined]
            tracker.phase = RecoveryPhase.HEALTHY
            tracker.probation_streak = 0
            tracker.restoring_step = 0
            tracker.weight_multiplier = 1.0
            tracker.last_reason = "Cleared fault -> HEALTHY"

    def step_modalities(
        self,
        modalities: list[ModalityStatus],
        *,
        faulted_modalities: set[Modality] | None = None,
        bank_sdna: dict[str, Any] | None = None,
        ghost_errors: dict[Modality, float] | None = None,
        advance_handshake: bool = True,
    ) -> tuple[list[ModalityStatus], dict[Modality, float], list[SystemEvent]]:
        """Apply recovery state transitions & multipliers to physical ModalityStatus entries."""
        events: list[SystemEvent] = []
        updated: list[ModalityStatus] = []
        multipliers: dict[Modality, float] = {}
        faulted_set = faulted_modalities or set()
        sdna_map = bank_sdna or {}
        ghost_map = ghost_errors or {}

        with self._lock:
            if self._pending_events:
                events.extend(self._pending_events)
                self._pending_events.clear()

            for st in modalities:
                if st.modality not in PHYSICAL_MODALITIES:
                    updated.append(st)
                    continue

                mod_sdna = sdna_map.get(st.modality.value, {})
                sdna_feats = mod_sdna.get("features") if isinstance(mod_sdna, dict) else None
                ghost_err = ghost_map.get(st.modality)
                is_clean_unfaulted = (
                    st.availability != Availability.MISSING
                    and st.failure_type == FailureType.NONE
                    and st.modality not in faulted_set
                )
                step_reliability = (
                    max(float(st.reliability), DEFAULT_HEALTH_THRESHOLD)
                    if is_clean_unfaulted
                    else float(st.reliability)
                )

                if advance_handshake:
                    meta = self._machine.step_modality(
                        st.modality,
                        reliability=step_reliability,
                        failure_type=st.failure_type.value,
                        signal_dna_features=sdna_feats,
                        ghost_error=ghost_err,
                    )
                    phase = RecoveryPhase(str(meta["phase"]))
                    mult = float(meta["weight_multiplier"])  # type: ignore[arg-type]
                    prev_phase = RecoveryPhase(str(meta["previous_phase"]))
                    if prev_phase != phase:
                        events.append(
                            self._transition_event(
                                modality=st.modality,
                                previous_phase=prev_phase,
                                phase=phase,
                                reason=str(meta.get("reason", "")),
                                rolled_back=bool(meta.get("rolled_back", False)),
                            )
                        )
                else:
                    # Re-evaluate current paused frame without consuming probation/restoring ticks.
                    tracker = self._machine.tracker(st.modality)  # type: ignore[attr-defined]
                    check = evaluate_recovery_check(
                        reliability=step_reliability,
                        failure_type=st.failure_type.value,
                        signal_dna_features=sdna_feats,
                    )
                    if not check.passed and tracker.phase != RecoveryPhase.FAILED:
                        prev_phase = tracker.phase
                        self._machine.mark_failed(st.modality, reason="; ".join(check.reasons))
                        events.append(
                            self._transition_event(
                                modality=st.modality,
                                previous_phase=prev_phase,
                                phase=RecoveryPhase.FAILED,
                                reason="; ".join(check.reasons),
                                rolled_back=(prev_phase != RecoveryPhase.HEALTHY),
                            )
                        )
                    elif (
                        st.failure_type == FailureType.NONE
                        and check.passed
                        and tracker.phase == RecoveryPhase.FAILED
                    ):
                        # Wait cleanly in FAILED until explicit reconnect handshake starts.
                        pass
                    phase = tracker.phase
                    mult = float(tracker.weight_multiplier)

                multipliers[st.modality] = mult
                updated.append(st.model_copy(update={"recovery_phase": phase}))

        return updated, multipliers, events

    def status_entries(self) -> list[RecoveryStatusEntry]:
        """Return per-modality recovery phase, ghost error, and latency once HEALTHY."""
        with self._lock:
            out: list[RecoveryStatusEntry] = []
            for item in self._machine.status_items():
                tracker = self._machine.tracker(item.modality)  # type: ignore[attr-defined]
                latency = (
                    tracker.last_transition_ms
                    if item.recovery_phase == RecoveryPhase.HEALTHY
                    else None
                )
                out.append(
                    RecoveryStatusEntry(
                        modality=item.modality,
                        recovery_phase=item.recovery_phase,
                        ghost_error=item.ghost_error,
                        latency_ms=latency,
                    )
                )
            return out

    def multipliers(self) -> dict[Modality, float]:
        """Return current per-modality weight multipliers cleanly."""
        with self._lock:
            return dict(self._machine.multipliers())

    def record_ghost_errors(self, ghost_errors: dict[Modality, float]) -> None:
        """Store latest Ghost v2 reveal normalized RMSE on per-modality recovery trackers."""
        if not ghost_errors:
            return
        with self._lock:
            for mod, err in ghost_errors.items():
                if mod in PHYSICAL_MODALITIES:
                    tracker = self._machine.tracker(mod)  # type: ignore[attr-defined]
                    tracker.ghost_error = float(err)

    @staticmethod
    def _transition_event(
        *,
        modality: Modality,
        previous_phase: RecoveryPhase,
        phase: RecoveryPhase,
        reason: str,
        rolled_back: bool,
    ) -> SystemEvent:
        if phase == RecoveryPhase.FAILED:
            return SystemEvent(
                ts=datetime.now(UTC),
                level=EventLevel.ERROR if rolled_back else EventLevel.WARN,
                modality=modality,
                message=(
                    f"{modality.value.capitalize()} recovery rolled back to FAILED: {reason}"
                    if rolled_back
                    else f"{modality.value.capitalize()} faulted ({previous_phase.value} -> failed)"
                ),
                kind=EventKind.FAILURE,
            )
        level = EventLevel.INFO if phase == RecoveryPhase.HEALTHY else EventLevel.WARN
        return SystemEvent(
            ts=datetime.now(UTC),
            level=level,
            modality=modality,
            message=(
                f"{modality.value.capitalize()} recovery: "
                f"{previous_phase.value} -> {phase.value} ({reason})"
            ),
            kind=EventKind.RECOVERY,
        )
