from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.schemas.enums import EventKind, EventLevel, Modality, Provenance, Source
from app.schemas.status import MachineInfo, ModalityStatus
from app.schemas.trust import TrustEnvelope


class SystemEvent(BaseModel):
    """Timeline event emitted on failure, recovery, abstention, or reconstruction reveal."""

    ts: datetime
    level: EventLevel
    modality: Modality | None = None
    message: str
    kind: EventKind
    details: dict[str, Any] | None = None


class ReconstructionReveal(BaseModel):
    """Reveal metric emitted when a previously inferred modality returns observed."""

    modality: Modality
    window_id: str
    method: str
    gap_length: int = Field(ge=1)
    primary_feature: str
    estimated_value: float
    observed_value: float
    interval_low: float
    interval_high: float
    primary_abs_error: float = Field(ge=0.0)
    primary_inside_band: bool
    nrmse: float = Field(ge=0.0)
    mae: float = Field(ge=0.0)
    interval_hit_rate: float = Field(ge=0.0, le=1.0)
    observed_at: datetime


class GhostStatus(BaseModel):
    """Ghost Channel inference metadata & conformal bounds when a modality is reconstructed."""

    modality: Modality
    inferred: bool
    uncertainty: float = Field(ge=0.0, le=1.0)
    observed: bool = False
    inferred_features: dict[str, float] | None = None
    interval_low: dict[str, float] | None = None
    interval_high: dict[str, float] | None = None
    method: str | None = None
    gap_length: int = Field(default=0, ge=0)
    coverage_target: float = Field(default=0.90, ge=0.0, le=1.0)
    summary_metric_name: str | None = None
    summary_value: float | None = None
    summary_low: float | None = None
    summary_high: float | None = None

    @model_validator(mode="after")
    def _validate_observed_invariant(self) -> GhostStatus:
        if self.inferred and self.observed:
            raise ValueError("Inferred GhostStatus cannot carry observed=True.")
        return self


class StreamFrame(BaseModel):
    """Complete replay/stream frame pushed over WebSocket /ws/stream."""

    seq: int = Field(ge=0)
    ts: datetime
    run_id: str
    window_id: str
    source: Source = Source.REPLAY
    data_origin: Source = Source.REPLAY
    observed: bool | None = None
    machine: MachineInfo
    modalities: list[ModalityStatus]
    trust: TrustEnvelope
    signals: dict[str, list[float]]
    ghost: GhostStatus | None = None
    reconstruction_reveal: list[ReconstructionReveal] = Field(default_factory=list)
    events: list[SystemEvent] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    source_t_start_s: float | None = Field(default=None, ge=0.0)
    source_t_end_s: float | None = Field(default=None, ge=0.0)
    next_hop_s: float | None = Field(default=None, ge=0.0)
    replay_speed: float | None = Field(default=None, ge=0.25, le=8.0)
    replay_paused: bool | None = None
    replay_loop: bool | None = None

    @model_validator(mode="after")
    def _validate_frame_observed_invariant(self) -> StreamFrame:
        has_inferred_ghost = self.ghost is not None and self.ghost.inferred
        has_inferred_mod = any(m.provenance == Provenance.INFERRED for m in self.modalities)
        is_inferred = has_inferred_ghost or has_inferred_mod
        if self.observed is None:
            self.observed = not is_inferred
        elif self.observed and is_inferred:
            raise ValueError("Frames carrying inferred estimates cannot set observed=True.")
        return self
