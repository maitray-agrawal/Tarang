from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.api.deps import get_replay_service
from app.schemas import TrustEnvelope

router = APIRouter(prefix="/api", tags=["trust"])


@router.get("/trust/latest", response_model=TrustEnvelope)
def trust_latest(request: Request) -> TrustEnvelope:
    """Return the latest calibrated TrustEnvelope."""
    return get_replay_service(request).get_trust_latest()


@router.get("/trust/{window_id}")
def trust_by_window(window_id: str) -> dict[str, object]:
    """Placeholder until per-window TrustEnvelope lookup is wired in Day 3/4."""
    raise HTTPException(
        status_code=501,
        detail=f"Per-window TrustEnvelope lookup for '{window_id}' is not implemented yet.",
    )
