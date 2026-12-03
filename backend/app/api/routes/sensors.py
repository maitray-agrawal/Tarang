from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_health_provider, get_replay_service, no_extra_query
from app.schemas import ModalityStatus

router = APIRouter(prefix="/api", tags=["sensors"])


@router.get(
    "/sensors/health",
    response_model=list[ModalityStatus],
    dependencies=[Depends(no_extra_query)],
)
def sensors_health(request: Request) -> list[ModalityStatus]:
    """Return latest ModalityStatus entries evaluated via the injected HealthProvider."""
    return get_replay_service(request).get_sensors_health(
        provider=get_health_provider(request)
    )
