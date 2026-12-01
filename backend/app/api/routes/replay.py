from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import get_replay_service

router = APIRouter(prefix="/api/replay", tags=["replay"])


class ReplayStartBody(BaseModel):
    """Request payload for POST /api/replay/start."""

    run_id: str
    speed: float = Field(default=1.0, gt=0.0, le=20.0)


class ReplaySeekBody(BaseModel):
    """Request payload for POST /api/replay/seek."""

    seq: int = Field(ge=0)


@router.post("/start")
def start_replay(body: ReplayStartBody, request: Request) -> dict[str, Any]:
    """Start or restart replay for a selected run_id and speed."""
    try:
        frame = get_replay_service(request).start(run_id=body.run_id, speed=body.speed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "status": "started",
        "run_id": frame.run_id,
        "seq": frame.seq,
        "speed": body.speed,
        "data_origin": frame.data_origin.value,
    }


@router.post("/pause")
def pause_replay(request: Request) -> dict[str, Any]:
    """Pause the active replay stream."""
    return get_replay_service(request).pause()


@router.post("/resume")
def resume_replay(request: Request) -> dict[str, Any]:
    """Resume a paused replay stream."""
    return get_replay_service(request).resume()


@router.post("/seek")
def seek_replay(body: ReplaySeekBody, request: Request) -> dict[str, Any]:
    """Seek replay playback cursor to a specific sequence index."""
    frame = get_replay_service(request).seek(body.seq)
    return {"seq": frame.seq, "window_id": frame.window_id}
