"""REST endpoints for bounded, validated fault injection lifecycle via FaultService."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.deps import get_fault_service, get_replay_service, no_extra_query
from app.core.security import ALLOWED_FAULT_SEVERITIES, validate_slug_id
from app.schemas import FailureType, FaultCreatedResponse, FaultSpec, Modality

router = APIRouter(prefix="/api", tags=["failures"])


class FailureCreateBody(BaseModel):
    """Hardened FaultSpec payload for POST /api/failures (preset enum & discrete severity)."""

    model_config = ConfigDict(extra="forbid")

    modality: Modality
    type: FailureType
    severity: float
    start_s: float = Field(default=0.0, ge=0.0, le=3600.0)
    duration_s: float | None = Field(default=None, ge=0.0, le=600.0)
    seed: int = Field(default=42, ge=0, le=2147483647)

    @field_validator("severity")
    @classmethod
    def _validate_severity_bucket(cls, val: float) -> float:
        if float(val) not in ALLOWED_FAULT_SEVERITIES:
            raise ValueError("severity must be in {0.5, 1.0}.")
        return float(val)

    def to_fault_spec(self) -> FaultSpec:
        """Convert validated API input into frozen internal FaultSpec schema."""
        return FaultSpec(
            modality=self.modality,
            type=self.type,
            severity=self.severity,
            start_s=self.start_s,
            duration_s=self.duration_s,
            seed=self.seed,
        )


@router.post(
    "/failures",
    response_model=FaultCreatedResponse,
    dependencies=[Depends(no_extra_query)],
)
def create_failure(body: FailureCreateBody, request: Request) -> FaultCreatedResponse:
    """Register a validated precomputed FaultSpec against the visitor's replay session."""
    replay = get_replay_service(request)
    fault_service = get_fault_service(request)
    try:
        current = replay.current_frame()
        run_id = current.run_id
        window_id: str | None = current.window_id
    except RuntimeError:
        run_id = "global"
        window_id = None
    try:
        fault_id = fault_service.register_fault(
            body.to_fault_spec(),
            run_id=run_id,
            require_preset=True,
            window_id=window_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    replay.refresh_current_frame()
    return FaultCreatedResponse(fault_id=fault_id)


@router.delete("/failures/{fault_id}", dependencies=[Depends(no_extra_query)])
def delete_failure(fault_id: str, request: Request) -> dict[str, object]:
    """Clear/deactivate a registered fault injection within this session."""
    clean_id = validate_slug_id(fault_id, field_name="fault_id")
    replay = get_replay_service(request)
    fault_service = get_fault_service(request)
    removed_mod = fault_service.peek_fault_modality(clean_id)
    cleared = fault_service.clear_fault(clean_id)
    if not cleared:
        raise HTTPException(status_code=404, detail="Fault injection was not found.")
    current_run_id: str | None = None
    try:
        current_run_id = replay.current_frame().run_id
    except RuntimeError:
        current_run_id = None
    if removed_mod is not None and not fault_service.has_active_fault_for_modality(
        removed_mod, run_id=current_run_id
    ):
        replay.recovery_service.reset_modality(removed_mod)
    replay.refresh_current_frame()
    return {"cleared": True, "fault_id": clean_id}
