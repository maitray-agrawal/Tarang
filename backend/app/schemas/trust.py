from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.enums import MachineState, Source


class TrustEnvelope(BaseModel):
    """Calibrated prediction, uncertainty, abstention, and evidence counts."""

    state: MachineState
    probs: dict[MachineState, float]
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    abstained: bool
    abstain_reason: str | None = None
    observed_count: int = Field(ge=0)
    inferred_count: int = Field(ge=0)
    model_version: str
    data_origin: Source = Source.REPLAY
