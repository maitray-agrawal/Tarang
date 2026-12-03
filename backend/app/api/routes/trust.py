from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.deps import get_replay_service, no_extra_query
from app.core.security import validate_slug_id
from app.schemas import TrustEnvelope

router = APIRouter(prefix="/api", tags=["trust"])


@router.get("/trust/latest", response_model=TrustEnvelope, dependencies=[Depends(no_extra_query)])
def trust_latest(request: Request) -> TrustEnvelope:
    """Return the latest calibrated TrustEnvelope for the active session."""
    return get_replay_service(request).get_trust_latest()


@router.get("/trust/{window_id}", dependencies=[Depends(no_extra_query)])
def trust_by_window(window_id: str) -> dict[str, object]:
    """Placeholder until per-window TrustEnvelope lookup is wired in Day 3/4."""
    clean_id = validate_slug_id(window_id, field_name="window_id")
    raise HTTPException(
        status_code=501,
        detail=f"Per-window TrustEnvelope lookup for '{clean_id}' is not implemented yet.",
    )
