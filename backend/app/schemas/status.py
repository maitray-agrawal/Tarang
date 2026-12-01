from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.enums import Availability, FailureType, Modality, Provenance, RecoveryPhase


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    version: str
    model_loaded: bool


class MachineInfo(BaseModel):
    """Machine context snapshot included in stream frames."""

    id: str
    spindle_rpm: float
    feed_mm_min: float
    tool: str


class ModalityStatus(BaseModel):
    """Per-modality health, provenance, recovery phase, and fusion weight."""

    modality: Modality
    availability: Availability
    reliability: float = Field(ge=0.0, le=1.0)
    failure_type: FailureType
    recovery_phase: RecoveryPhase
    provenance: Provenance
    weight: float = Field(ge=0.0, le=1.0)
