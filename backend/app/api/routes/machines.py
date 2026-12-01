from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.deps import get_replay_service
from app.schemas import MachineInfo

router = APIRouter(prefix="/api", tags=["machines"])


@router.get("/machines", response_model=list[MachineInfo])
def list_machines(request: Request) -> list[MachineInfo]:
    """List monitored CNC machines configured in the active store."""
    return get_replay_service(request).get_machines()
