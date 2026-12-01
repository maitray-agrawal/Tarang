from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas import ReconnectRequest

router = APIRouter(prefix="/api", tags=["day3-4-stubs"])


def _not_implemented(feature: str) -> HTTPException:
    return HTTPException(
        status_code=501,
        detail=f"{feature} is not implemented yet; scheduled for Day 3-4.",
    )


@router.post("/recovery/reconnect")
def reconnect_modality(body: ReconnectRequest) -> dict[str, object]:
    """Stub for recovery handshake initiation (Day 4)."""
    raise _not_implemented(f"Recovery reconnect ({body.modality.value})")


@router.get("/recovery/status")
def recovery_status() -> dict[str, object]:
    """Stub for recovery phase status (Day 4)."""
    raise _not_implemented("Recovery status")


@router.post("/whatif/run")
def run_whatif() -> dict[str, object]:
    """Stub for What-If baseline comparison (Day 3/4)."""
    raise _not_implemented("What-If scenario evaluation")


@router.get("/experiments")
def list_experiments() -> dict[str, object]:
    """Stub for E1-E7 stored experiment artifacts (Day 4)."""
    raise _not_implemented("Experiment artifacts listing")


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, object]:
    """Stub for single E1-E7 stored experiment artifact (Day 4)."""
    raise _not_implemented(f"Experiment lookup ({experiment_id})")
