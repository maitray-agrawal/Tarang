"""Typed data models for TARANG multi-sensor milling dataset ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.enums import MachineState

RAW_LABEL_TO_STATE: dict[str, MachineState] = {
    "0": MachineState.NORMAL,
    "1": MachineState.ABNORMAL,
    "2": MachineState.DEFECTIVE_TOOL,
}


@dataclass(frozen=True)
class LabelInterval:
    """Single cutting-path label interval from label.csv."""

    start_s: float
    end_s: float
    raw_label: str
    state: MachineState
    direction: str = ""
    spindle_rpm: float = 0.0
    ap_mm: float = 0.0
    ae_mm: float = 0.0
    feed_mm_s: float = 0.0
    teeth: int = 0
    diameter_mm: float = 0.0
    tool: str = ""
    workpiece: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload


@dataclass(frozen=True)
class SensorStreamDescriptor:
    """Measured metadata and physical unit provenance for one modality stream in a run."""

    modality: str
    file_paths: list[str]
    sample_rate_hz: float
    duration_s: float
    t_start_s: float
    t_end_s: float
    sample_count: int
    channels: list[str]
    unit: str
    available: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunManifest:
    """Complete verified ingestion descriptor for a single machining run."""

    machine_config: str
    run_id: str
    root_dir: str
    streams: dict[str, SensorStreamDescriptor]
    labels: list[LabelInterval]
    common_window_s: tuple[float, float]
    time_coverage_pct: float
    label_coverage_pct: float
    class_counts: dict[str, int] = field(default_factory=dict)
    class_durations_s: dict[str, float] = field(default_factory=dict)
    workpiece: str = ""
    tool: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_config": self.machine_config,
            "run_id": self.run_id,
            "root_dir": self.root_dir,
            "streams": {k: v.to_dict() for k, v in self.streams.items()},
            "label_count": len(self.labels),
            "common_window_s": [self.common_window_s[0], self.common_window_s[1]],
            "time_coverage_pct": self.time_coverage_pct,
            "label_coverage_pct": self.label_coverage_pct,
            "class_counts": self.class_counts,
            "class_durations_s": self.class_durations_s,
            "workpiece": self.workpiece,
            "tool": self.tool,
        }


@dataclass
class AlignedWindow:
    """Synchronized multi-modal window sliced from a verified machining run."""

    window_id: str
    machine_config: str
    run_id: str
    start_s: float
    end_s: float
    label: MachineState | None
    label_overlap_ratio: float
    available_modalities: dict[str, bool]
    vibration_data: np.ndarray | None
    vibration_sr_hz: float
    acoustic_data: dict[str, np.ndarray]
    acoustic_sr_hz: float
    mtconnect_rows: pd.DataFrame
    unit_metadata: dict[str, str] = field(default_factory=dict)
