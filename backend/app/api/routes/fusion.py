from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.api.deps import get_replay_service

router = APIRouter(prefix="/api", tags=["fusion"])


@router.get("/fusion/weights")
def fusion_weights(request: Request) -> dict[str, Any]:
    """Return current reliability-conditioned fusion weights and recent history."""
    return get_replay_service(request).get_fusion_weights()
