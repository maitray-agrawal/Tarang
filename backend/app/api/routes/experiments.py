"""REST endpoints serving validated ExperimentResult JSONs from MODEL_DIR/experiments."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.deps import no_extra_query
from app.core.security import validate_slug_id
from app.schemas import ExperimentResult
from app.services.inference import resolve_experiments_dir

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["experiments"])


def _load_experiment_file(path: Path) -> ExperimentResult | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ExperimentResult.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - skip malformed entries safely
        logger.warning("Skipping invalid experiment file %s: %s", path.name, exc)
        return None


def _load_all_experiments(request: Request) -> list[ExperimentResult]:
    settings = request.app.state.settings
    exp_dir = resolve_experiments_dir(settings.MODEL_DIR)
    if exp_dir is None:
        return []
    results: list[ExperimentResult] = []
    for path in sorted(exp_dir.glob("*.json"), key=lambda p: p.name):
        parsed = _load_experiment_file(path)
        if parsed is not None:
            results.append(parsed)
    return results


@router.get(
    "/experiments",
    response_model=list[ExperimentResult],
    dependencies=[Depends(no_extra_query)],
)
def list_experiments(request: Request) -> list[ExperimentResult]:
    """List ExperimentResult records from `MODEL_DIR/experiments` sorted by file id."""
    return _load_all_experiments(request)


@router.get(
    "/experiments/{experiment_id}",
    response_model=ExperimentResult,
    dependencies=[Depends(no_extra_query)],
)
def get_experiment(experiment_id: str, request: Request) -> ExperimentResult:
    """Return a single ExperimentResult by validated slug id."""
    clean_id = validate_slug_id(experiment_id, field_name="experiment_id")
    settings = request.app.state.settings
    exp_dir = resolve_experiments_dir(settings.MODEL_DIR)
    if exp_dir is None:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment '{clean_id}' was not found.",
        )

    direct = (exp_dir / f"{clean_id}.json").resolve()
    if direct.parent == exp_dir and direct.is_file():
        parsed = _load_experiment_file(direct)
        if parsed is not None:
            return parsed

    for item in _load_all_experiments(request):
        if item.id == clean_id:
            return item

    raise HTTPException(
        status_code=404,
        detail=f"Experiment '{clean_id}' was not found.",
    )
