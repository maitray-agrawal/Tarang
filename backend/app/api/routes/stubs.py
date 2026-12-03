from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from app.api.deps import no_extra_query
from app.core.security import validate_slug_id
from app.schemas import Modality

router = APIRouter(prefix="/api", tags=["day3-4-stubs"])


class ReconnectBody(BaseModel):
    """Strict Day 3-4 stub payload for POST /api/recovery/reconnect."""

    model_config = ConfigDict(extra="forbid")

    modality: Modality


def _not_implemented(feature: str) -> HTTPException:
    return HTTPException(
        status_code=501,
        detail=f"{feature} is not implemented yet; scheduled for Day 3-4.",
    )


@router.post("/recovery/reconnect", dependencies=[Depends(no_extra_query)])
def reconnect_modality(body: ReconnectBody) -> dict[str, object]:
    """Stub for recovery handshake initiation (Day 4)."""
    raise _not_implemented(f"Recovery reconnect ({body.modality.value})")


@router.get("/recovery/status", dependencies=[Depends(no_extra_query)])
def recovery_status() -> dict[str, object]:
    """Stub for recovery phase status (Day 4)."""
    raise _not_implemented("Recovery status")


@router.post("/whatif/run", dependencies=[Depends(no_extra_query)])
def run_whatif() -> dict[str, object]:
    """Stub for What-If baseline comparison (Day 3/4)."""
    raise _not_implemented("What-If scenario evaluation")


@router.get("/experiments", dependencies=[Depends(no_extra_query)])
def list_experiments() -> dict[str, object]:
    """Stub for E1-E7 stored experiment artifacts (Day 4)."""
    raise _not_implemented("Experiment artifacts listing")


@router.get("/experiments/{experiment_id}", dependencies=[Depends(no_extra_query)])
def get_experiment(experiment_id: str) -> dict[str, object]:
    """Stub for single E1-E7 stored experiment artifact (Day 4)."""
    clean_id = validate_slug_id(experiment_id, field_name="experiment_id")
    raise _not_implemented(f"Experiment lookup ({clean_id})")
