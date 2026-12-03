from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import get_replay_service, no_extra_query
from app.core.security import RUN_ID_PATTERN

router = APIRouter(prefix="/api/replay", tags=["replay"])


class ReplayStartBody(BaseModel):
    """Hardened request payload for POST /api/replay/start."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=40, pattern=RUN_ID_PATTERN)
    speed: float = Field(default=1.0, ge=0.25, le=8.0)


class ReplaySeekBody(BaseModel):
    """Hardened request payload for POST /api/replay/seek."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=0, le=100000)


@router.post("/start", dependencies=[Depends(no_extra_query)])
def start_replay(body: ReplayStartBody, request: Request) -> dict[str, Any]:
    """Start or restart replay for a validated run_id in the session."""
    try:
        frame = get_replay_service(request).start(run_id=body.run_id, speed=body.speed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Requested run_id was not found.") from exc
    return {
        "status": "started",
        "run_id": frame.run_id,
        "seq": frame.seq,
        "speed": body.speed,
        "data_origin": frame.data_origin.value,
    }


@router.post("/pause", dependencies=[Depends(no_extra_query)])
def pause_replay(request: Request) -> dict[str, Any]:
    """Pause the active session replay stream."""
    return get_replay_service(request).pause()


@router.post("/resume", dependencies=[Depends(no_extra_query)])
def resume_replay(request: Request) -> dict[str, Any]:
    """Resume a paused session replay stream."""
    return get_replay_service(request).resume()


@router.post("/seek", dependencies=[Depends(no_extra_query)])
def seek_replay(body: ReplaySeekBody, request: Request) -> dict[str, Any]:
    """Seek replay playback cursor within run bounds."""
    try:
        frame = get_replay_service(request).seek(body.seq)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"seq": frame.seq, "window_id": frame.window_id}
