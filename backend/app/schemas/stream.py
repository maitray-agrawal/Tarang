from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.enums import EventKind, EventLevel, Modality, Source
from app.schemas.status import MachineInfo, ModalityStatus
from app.schemas.trust import TrustEnvelope


class SystemEvent(BaseModel):
    """Timeline event emitted on failure, recovery, or abstention."""

    ts: datetime
    level: EventLevel
    modality: Modality | None = None
    message: str
    kind: EventKind


class GhostStatus(BaseModel):
    """Ghost Channel inference metadata when a modality is reconstructed."""

    modality: Modality
    inferred: bool
    uncertainty: float = Field(ge=0.0, le=1.0)


class StreamFrame(BaseModel):
    """Complete replay/stream frame pushed over WebSocket /ws/stream."""

    seq: int = Field(ge=0)
    ts: datetime
    run_id: str
    window_id: str
    source: Source = Source.REPLAY
    data_origin: Source = Source.REPLAY
    machine: MachineInfo
    modalities: list[ModalityStatus]
    trust: TrustEnvelope
    signals: dict[str, list[float]]
    ghost: GhostStatus | None = None
    events: list[SystemEvent] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    source_t_start_s: float | None = Field(default=None, ge=0.0)
    source_t_end_s: float | None = Field(default=None, ge=0.0)
    next_hop_s: float | None = Field(default=None, ge=0.0)
    replay_speed: float | None = Field(default=None, ge=0.25, le=8.0)
    replay_paused: bool | None = None
    replay_loop: bool | None = None
