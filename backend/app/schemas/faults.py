from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.enums import FailureType, Modality, RecoveryPhase


class FaultSpec(BaseModel):
    """Specification for injecting a seeded sensor fault."""

    modality: Modality
    type: FailureType
    severity: float = Field(ge=0.0, le=1.0)
    start_s: float = Field(ge=0.0)
    duration_s: float | None = Field(default=None, ge=0.0)
    seed: int = 42


class FaultCreatedResponse(BaseModel):
    """Response returned when a fault injection is registered."""

    fault_id: str


class ReconnectRequest(BaseModel):
    """Request body for POST /api/recovery/reconnect."""

    modality: Modality


class ReconnectResponse(BaseModel):
    """Response returned when a modality reconnect handshake begins."""

    modality: Modality
    recovery_phase: RecoveryPhase


class RecoveryStatusItem(BaseModel):
    """Per-modality recovery phase and Ghost Channel error upon return."""

    modality: Modality
    recovery_phase: RecoveryPhase
    ghost_error: float | None = None
