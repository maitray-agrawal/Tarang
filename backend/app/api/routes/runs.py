from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.api.deps import get_replay_service

router = APIRouter(prefix="/api", tags=["runs"])


@router.get("/runs")
def list_runs(request: Request) -> list[dict[str, Any]]:
    """List replayable machining runs with provenance metadata."""
    return get_replay_service(request).get_runs()
