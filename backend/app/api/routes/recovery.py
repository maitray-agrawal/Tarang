"""REST endpoints for sensor recovery handshakes and per-modality recovery status."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from app.api.deps import get_fault_service, get_recovery_service, get_replay_service, no_extra_query
from app.schemas import Modality, ReconnectResponse
from app.services.recovery import RecoveryStatusEntry

router = APIRouter(prefix="/api/recovery", tags=["recovery"])


class ReconnectBody(BaseModel):
    """Hardened request body for POST /api/recovery/reconnect."""

    model_config = ConfigDict(extra="forbid")

    modality: Modality


@router.post(
    "/reconnect",
    response_model=ReconnectResponse,
    dependencies=[Depends(no_extra_query)],
)
def reconnect_modality(body: ReconnectBody, request: Request) -> ReconnectResponse:
    """Initiate sensor recovery handshake (`FAILED -> PROBATION`) for one modality."""
    replay = get_replay_service(request)
    recovery = get_recovery_service(request)
    fault_service = get_fault_service(request)
    try:
        phase = recovery.reconnect(body.modality, fault_service=fault_service)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    replay.refresh_current_frame()
    return ReconnectResponse(modality=body.modality, recovery_phase=phase)


@router.get(
    "/status",
    response_model=list[RecoveryStatusEntry],
    dependencies=[Depends(no_extra_query)],
)
def recovery_status(request: Request) -> list[RecoveryStatusEntry]:
    """Return per-modality recovery phase, Ghost error, and latency once HEALTHY."""
    return get_recovery_service(request).status_entries()
