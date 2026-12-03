from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import get_replay_service
from app.core.security import forbid_unknown_query_params
from app.schemas import SystemEvent

router = APIRouter(prefix="/api", tags=["events"])


def _events_query_guard(request: Request) -> None:
    forbid_unknown_query_params(request, allowed=frozenset({"limit"}))


@router.get(
    "/events",
    response_model=list[SystemEvent],
    dependencies=[Depends(_events_query_guard)],
)
def list_events(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[SystemEvent]:
    """Return recent SystemEvent records ordered newest-first for the visitor's session."""
    return get_replay_service(request).get_events(limit=limit)
