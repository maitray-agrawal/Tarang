from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request

from app.api.deps import get_replay_service
from app.schemas import SystemEvent

router = APIRouter(prefix="/api", tags=["events"])


@router.get("/events", response_model=list[SystemEvent])
def list_events(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[SystemEvent]:
    """Return recent SystemEvent records ordered newest-first."""
    return get_replay_service(request).get_events(limit=limit)
