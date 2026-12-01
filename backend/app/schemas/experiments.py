from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class MetricSummary(BaseModel):
    """Mean and standard deviation across evaluation seeds."""

    mean: float
    std: float


class ExperimentRow(BaseModel):
    """Per-method benchmark metrics for a single experiment."""

    method: str
    macro_f1: MetricSummary
    pr_auc: MetricSummary
    ece: MetricSummary
    brier: MetricSummary
    coverage: MetricSummary
    selective_risk: MetricSummary
    retention: MetricSummary


class RiskCoverageCurve(BaseModel):
    """Selective risk vs coverage curve points for a method."""

    method: str
    points: list[tuple[float, float]]


class ExperimentResult(BaseModel):
    """Stored benchmark artifact for experiments E1-E7."""

    id: str
    name: str
    seeds: int = Field(ge=1)
    rows: list[ExperimentRow]
    risk_coverage: list[RiskCoverageCurve]
    config_hash: str
    created_at: datetime
