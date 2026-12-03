from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_replay_service, no_extra_query

router = APIRouter(prefix="/api", tags=["runs"])


@router.get("/runs", dependencies=[Depends(no_extra_query)])
def list_runs(request: Request) -> list[dict[str, Any]]:
    """List replayable machining runs with provenance metadata."""
    return get_replay_service(request).get_runs()
