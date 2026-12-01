"""Injectable sensor health evaluation providers (default: availability-only)."""

from __future__ import annotations

import inspect
import logging
from abc import ABC, abstractmethod
from typing import Any

from app.schemas import (
    Availability,
    FailureType,
    FaultSpec,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
)

logger = logging.getLogger(__name__)

PHYSICAL_MODALITIES: tuple[Modality, ...] = (
    Modality.VIBRATION,
    Modality.ACOUSTIC,
    Modality.POWER,
)


class HealthProvider(ABC):
    """Interface for evaluating per-modality availability, reliability, and fusion weights."""

    @abstractmethod
    def evaluate(
        self,
        *,
        window_meta: dict[str, Any] | None = None,
        features: dict[str, float] | None = None,
        active_faults: dict[Modality, FaultSpec] | None = None,
    ) -> list[ModalityStatus]:
        """Return ordered ModalityStatus entries across physical modalities + MTConnect."""


def invoke_health_provider(
    provider: HealthProvider,
    *,
    window_meta: dict[str, Any] | None = None,
    features: dict[str, float] | None = None,
    active_faults: dict[Modality, FaultSpec] | None = None,
    signals: dict[str, Any] | None = None,
) -> list[ModalityStatus]:
    """Call `provider.evaluate` forwarding `signals` only when supported by its signature."""
    sig = inspect.signature(provider.evaluate)
    if "signals" in sig.parameters:
        return provider.evaluate(
            window_meta=window_meta,
            features=features,
            active_faults=active_faults,
            signals=signals,
        )
    return provider.evaluate(
        window_meta=window_meta,
        features=features,
        active_faults=active_faults,
    )


class AvailabilityOnlyHealthProvider(HealthProvider):
    """Default HealthProvider until trained Signal DNA is mounted.

    Checks stream availability flags and active FaultService injections without fabricating
    learned reliability scores. Physical fusion weights sum strictly to 1.0 across
    available physical modalities; MTConnect weight is always 0.0.
    """

    def __init__(self) -> None:
        logger.info(
            "Using AvailabilityOnlyHealthProvider (default until Signal DNA model is loaded)"
        )

    def evaluate(
        self,
        *,
        window_meta: dict[str, Any] | None = None,
        features: dict[str, float] | None = None,
        active_faults: dict[Modality, FaultSpec] | None = None,
    ) -> list[ModalityStatus]:
        meta = window_meta or {}
        faults = active_faults or {}

        avail_flags = {
            Modality.VIBRATION: bool(meta.get("has_vibration", True)),
            Modality.ACOUSTIC: bool(meta.get("has_acoustic", True)),
            Modality.POWER: bool(meta.get("has_power", True)),
            Modality.MTCONNECT: bool(meta.get("has_mtconnect", True)),
        }

        raw_weights: dict[Modality, float] = {}
        provisional: list[ModalityStatus] = []
        for mod in PHYSICAL_MODALITIES:
            present = avail_flags[mod]
            fault = faults.get(mod)
            if fault is not None and fault.type != FailureType.NONE:
                is_missing = fault.type == FailureType.DROPOUT or fault.severity >= 0.99
                availability = Availability.MISSING if is_missing else Availability.DEGRADED
                rel = 0.0 if is_missing else round(max(0.05, 1.0 - float(fault.severity)), 4)
                phase = RecoveryPhase.FAILED if is_missing else RecoveryPhase.HEALTHY
                f_type = fault.type
                raw_weights[mod] = 0.0 if is_missing else rel
            elif not present:
                availability = Availability.MISSING
                rel = 0.0
                phase = RecoveryPhase.FAILED
                f_type = FailureType.DROPOUT
                raw_weights[mod] = 0.0
            else:
                availability = Availability.OBSERVED
                rel = 1.0
                phase = RecoveryPhase.HEALTHY
                f_type = FailureType.NONE
                raw_weights[mod] = 1.0

            provisional.append(
                ModalityStatus(
                    modality=mod,
                    availability=availability,
                    reliability=rel,
                    failure_type=f_type,
                    recovery_phase=phase,
                    provenance=Provenance.OBSERVED,
                    weight=0.0,
                )
            )

        total_w = sum(raw_weights.values())
        normalized: list[ModalityStatus] = []
        for item in provisional:
            w = round(raw_weights[item.modality] / total_w, 6) if total_w > 0 else 0.0
            normalized.append(item.model_copy(update={"weight": w}))

        mtc_present = avail_flags[Modality.MTCONNECT]
        mtc_fault = faults.get(Modality.MTCONNECT)
        normalized.append(
            ModalityStatus(
                modality=Modality.MTCONNECT,
                availability=(
                    Availability.OBSERVED
                    if (mtc_present and mtc_fault is None)
                    else Availability.DEGRADED
                ),
                reliability=1.0 if mtc_present else 0.0,
                failure_type=mtc_fault.type if mtc_fault else FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.0,
            )
        )
        return normalized
