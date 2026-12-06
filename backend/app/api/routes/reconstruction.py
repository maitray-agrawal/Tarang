"""REST endpoint exposing Ghost Channel v2 reconstruction state, intervals, and reveals."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_replay_service, no_extra_query

router = APIRouter(prefix="/api/reconstruction", tags=["reconstruction"])


@router.get("/latest", dependencies=[Depends(no_extra_query)])
def get_reconstruction_latest(request: Request) -> dict[str, Any]:
    """Return latest session reconstruction estimate (observed=False when inferred) and reveals."""
    replay = get_replay_service(request)
    frame = replay.current_frame()
    rec = replay.reconstruction_service
    if rec is not None:
        snap = rec.latest_snapshot()
        snap["run_id"] = frame.run_id
        snap["window_id"] = frame.window_id
        return snap
    return {
        "observed": frame.observed,
        "inferred": bool(frame.ghost and frame.ghost.inferred),
        "method": frame.ghost.method if frame.ghost else "disabled",
        "conformal_target_coverage": 0.90,
        "run_id": frame.run_id,
        "window_id": frame.window_id,
        "active_ghost": frame.ghost.model_dump(mode="json") if frame.ghost else None,
        "modalities_meta": {},
        "reveals": [r.model_dump(mode="json") for r in frame.reconstruction_reveal],
    }
