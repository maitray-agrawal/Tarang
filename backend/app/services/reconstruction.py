"""Session-isolated Ghost Channel v2 reconstruction & recovery-reveal service."""

from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from app.models.ghost.reconstruct_runtime import (
    NumpyReconstructionRuntime,
    ReconstructionEstimate,
    resolve_reconstruction_store,
)
from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    FailureType,
    GhostStatus,
    Modality,
    ModalityStatus,
    Provenance,
    ReconstructionReveal,
    RecoveryPhase,
    SystemEvent,
)

logger = logging.getLogger(__name__)
PHYSICAL_MODALITIES: tuple[Modality, ...] = (
    Modality.VIBRATION,
    Modality.ACOUSTIC,
    Modality.POWER,
)
MAX_HISTORY_PER_MODALITY = 16
MAX_REVEAL_HISTORY = 32


class ReconstructionService:
    """Thread-safe per-session orchestrator for temporary reconstruction & reveal checks."""

    def __init__(
        self,
        *,
        runtime: NumpyReconstructionRuntime | None = None,
        session_id: str = "default",
    ) -> None:
        self._runtime = runtime
        self._session_id = session_id
        self._lock = threading.RLock()
        self._active_run_id: str | None = None
        self._history: dict[Modality, deque[dict[str, float]]] = {
            m: deque(maxlen=MAX_HISTORY_PER_MODALITY) for m in PHYSICAL_MODALITIES
        }
        self._gap_counts: dict[Modality, int] = {m: 0 for m in PHYSICAL_MODALITIES}
        self._pending_estimates: dict[Modality, ReconstructionEstimate] = {}
        self._reveals: deque[ReconstructionReveal] = deque(maxlen=MAX_REVEAL_HISTORY)
        self._latest_ghost: GhostStatus | None = None

    @classmethod
    def from_model_dir(
        cls, model_dir: str | Path | None = None, *, session_id: str = "default"
    ) -> ReconstructionService:
        """Load pure-NumPy Reconstruction v2 runtime from model_store if present."""
        store = resolve_reconstruction_store(model_dir)
        if store is None:
            logger.warning("Reconstruction v2 runtime bundle missing; Ghost estimation disabled.")
            return cls(runtime=None, session_id=session_id)
        try:
            rt = NumpyReconstructionRuntime(store)
            logger.info("Loaded Reconstruction v2 runtime (%s) from %s", rt.global_method, store)
            return cls(runtime=rt, session_id=session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed loading Reconstruction v2 runtime (%s); disabled.", exc)
            return cls(runtime=None, session_id=session_id)

    def clone_for_session(self, session_id: str) -> ReconstructionService:
        """Create an isolated session instance sharing the read-only NumPy runtime."""
        return ReconstructionService(runtime=self._runtime, session_id=session_id)

    @property
    def runtime_method(self) -> str:
        return self._runtime.global_method if self._runtime is not None else "disabled"

    @property
    def enabled(self) -> bool:
        return self._runtime is not None

    def reset_run(self, run_id: str | None = None) -> None:
        """Clear run-local feature buffers and gap counters cleanly on run switch."""
        with self._lock:
            self._active_run_id = run_id
            for m in PHYSICAL_MODALITIES:
                self._history[m].clear()
                self._gap_counts[m] = 0
            self._pending_estimates.clear()
            self._latest_ghost = None

    def step_window(
        self,
        *,
        run_id: str,
        window_id: str,
        ts: datetime,
        modalities: list[ModalityStatus],
        clean_features: dict[str, Any],
        active_faults: set[Modality],
        advance: bool = True,
    ) -> tuple[
        list[ModalityStatus],
        GhostStatus | None,
        list[ReconstructionReveal],
        list[SystemEvent],
        dict[Modality, float],
    ]:
        """Update history buffers, infer failed channels safely, and compute reveal on recovery."""
        with self._lock:
            if self._active_run_id is None:
                self._active_run_id = run_id
            elif self._active_run_id != run_id:
                self.reset_run(run_id)

            if self._runtime is None:
                return list(modalities), None, [], [], {}

            updated_mods: list[ModalityStatus] = []
            reveals: list[ReconstructionReveal] = []
            events: list[SystemEvent] = []
            ghost_errors: dict[Modality, float] = {}
            latest_est: ReconstructionEstimate | None = None

            for st in modalities:
                if st.modality not in PHYSICAL_MODALITIES:
                    updated_mods.append(st)
                    continue

                is_faulted = (
                    st.modality in active_faults
                    or st.availability != Availability.OBSERVED
                    or st.failure_type != FailureType.NONE
                )
                in_probation = st.recovery_phase in {RecoveryPhase.FAILED, RecoveryPhase.PROBATION}

                if is_faulted or in_probation:
                    # Estimate from run history (never overwrite clean history with degraded data)
                    gap = (
                        (self._gap_counts[st.modality] + 1)
                        if advance
                        else max(1, self._gap_counts[st.modality])
                    )
                    if advance:
                        self._gap_counts[st.modality] = gap
                    est = self._runtime.estimate_from_history(
                        st.modality.value,
                        self._history[st.modality],
                        gap_length=gap,
                    )
                    if advance:
                        self._pending_estimates[st.modality] = est
                    latest_est = est
                    updated_mods.append(st.model_copy(update={"provenance": Provenance.INFERRED}))
                else:
                    # Clean observed window arrived for this modality
                    pending = self._pending_estimates.get(st.modality)
                    if pending is not None and advance:
                        comp = self._runtime.compare_reveal(
                            pending, clean_features, window_id=window_id
                        )
                        rev = ReconstructionReveal(
                            modality=st.modality,
                            window_id=comp.window_id,
                            method=comp.method,
                            gap_length=comp.gap_length,
                            primary_feature=comp.primary_feature,
                            estimated_value=comp.estimated_value,
                            observed_value=comp.observed_value,
                            interval_low=comp.interval_low,
                            interval_high=comp.interval_high,
                            primary_abs_error=comp.primary_abs_error,
                            primary_inside_band=comp.primary_inside_band,
                            nrmse=comp.nrmse,
                            mae=comp.mae,
                            interval_hit_rate=comp.interval_hit_rate,
                            observed_at=ts,
                        )
                        reveals.append(rev)
                        self._reveals.appendleft(rev)
                        ghost_errors[st.modality] = round(comp.nrmse, 4)
                        band_word = (
                            "inside 90% band"
                            if comp.primary_inside_band
                            else "outside 90% band"
                        )
                        events.append(
                            SystemEvent(
                                ts=ts,
                                level=EventLevel.INFO,
                                modality=st.modality,
                                kind=EventKind.RECONSTRUCTION_REVEAL,
                                message=(
                                    f"reconstruction_reveal ({st.modality.value} "
                                    f"{comp.primary_feature}): estimated "
                                    f"{comp.estimated_value:.4f}, observed "
                                    f"{comp.observed_value:.4f}, error "
                                    f"{comp.primary_abs_error:.4f} "
                                    f"(nRMSE {comp.nrmse:.3f}), {band_word}"
                                ),
                                details={
                                    "modality": st.modality.value,
                                    "primary_feature": comp.primary_feature,
                                    "estimated": comp.estimated_value,
                                    "observed": comp.observed_value,
                                    "error": comp.primary_abs_error,
                                    "nrmse": comp.nrmse,
                                    "interval_hit": comp.primary_inside_band,
                                    "interval_hit_rate": comp.interval_hit_rate,
                                    "gap_length": comp.gap_length,
                                },
                            )
                        )
                        self._pending_estimates.pop(st.modality, None)

                    if advance:
                        self._gap_counts[st.modality] = 0
                        # Record only genuine clean observed features
                        feat_cols = self._runtime.modalities[st.modality.value]["feature_names"]
                        snap = {
                            c: float(clean_features[c])
                            for c in feat_cols
                            if c in clean_features
                        }
                        if snap:
                            self._history[st.modality].append(snap)
                    updated_mods.append(st.model_copy(update={"provenance": Provenance.OBSERVED}))

            ghost_status: GhostStatus | None = None
            if latest_est is not None:
                ghost_status = GhostStatus(
                    modality=Modality(latest_est.modality),
                    inferred=True,
                    observed=False,
                    uncertainty=latest_est.uncertainty,
                    inferred_features=latest_est.inferred_features,
                    interval_low=latest_est.interval_low,
                    interval_high=latest_est.interval_high,
                    method=latest_est.method,
                    gap_length=latest_est.gap_length,
                    coverage_target=0.90,
                    summary_metric_name=latest_est.primary_feature,
                    summary_value=latest_est.summary_value,
                    summary_low=latest_est.summary_low,
                    summary_high=latest_est.summary_high,
                )
            self._latest_ghost = ghost_status
            return updated_mods, ghost_status, reveals, events, ghost_errors

    def latest_snapshot(self) -> dict[str, Any]:
        """Return latest reconstruction payload, method metadata, and reveal scoreboard."""
        with self._lock:
            is_inferred = self._latest_ghost is not None and self._latest_ghost.inferred
            modalities_meta = (
                {
                    mod: {
                        "method": cfg["method"],
                        "k_history": cfg["k_history"],
                        "primary_feature": cfg["primary_feature"],
                        "feature_count": len(cfg["feature_names"]),
                        "empirical_coverage_g1": cfg["empirical_coverage_g1"],
                    }
                    for mod, cfg in self._runtime.modalities.items()
                }
                if self._runtime is not None
                else {}
            )
            return {
                "observed": not is_inferred,
                "inferred": is_inferred,
                "method": self.runtime_method,
                "conformal_target_coverage": 0.90,
                "active_ghost": (
                    self._latest_ghost.model_dump(mode="json")
                    if self._latest_ghost is not None
                    else None
                ),
                "modalities_meta": modalities_meta,
                "reveals": [r.model_dump(mode="json") for r in self._reveals],
            }
