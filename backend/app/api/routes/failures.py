"""REST endpoints for seeded fault injection lifecycle via FaultService."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.api.deps import get_fault_service, get_replay_service
from app.schemas import FaultCreatedResponse, FaultSpec

router = APIRouter(prefix="/api", tags=["failures"])


@router.post("/failures", response_model=FaultCreatedResponse)
def create_failure(spec: FaultSpec, request: Request) -> FaultCreatedResponse:
    """Register a seeded FaultSpec against the active replay run."""
    replay = get_replay_service(request)
    fault_service = get_fault_service(request)
    try:
        run_id = replay.current_frame().run_id
    except RuntimeError:
        run_id = "global"
    fault_id = fault_service.register_fault(spec, run_id=run_id)
    return FaultCreatedResponse(fault_id=fault_id)


@router.delete("/failures/{fault_id}")
def delete_failure(fault_id: str, request: Request) -> dict[str, object]:
    """Clear/deactivate a registered fault injection."""
    fault_service = get_fault_service(request)
    cleared = fault_service.clear_fault(fault_id)
    if not cleared:
        raise HTTPException(status_code=404, detail=f"Fault '{fault_id}' not found.")
    return {"cleared": True, "fault_id": fault_id}
