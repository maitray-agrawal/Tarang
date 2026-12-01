"""Leakage-free sliding window generation inside synchronized cutting spans."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.models import LabelInterval, RunManifest
from app.schemas.enums import MachineState


@dataclass(frozen=True)
class WindowSpec:
    """Metadata for a single labeled fixed-duration time window within a run."""

    window_id: str
    machine_config: str
    run_id: str
    start_s: float
    end_s: float
    label: MachineState
    label_overlap_ratio: float
    tool: str
    workpiece: str


def _resolve_window_label(
    start_s: float,
    end_s: float,
    labels: list[LabelInterval],
    min_overlap_ratio: float,
) -> tuple[MachineState | None, float]:
    """Assign label iff a single class cleanly dominates >= min_overlap_ratio of the window."""
    dur = end_s - start_s
    if dur <= 0:
        return None, 0.0

    by_state: dict[str, float] = {}
    state_obj: dict[str, MachineState] = {}
    for iv in labels:
        if iv.end_s <= start_s:
            continue
        if iv.start_s >= end_s:
            break
        ov = min(end_s, iv.end_s) - max(start_s, iv.start_s)
        if ov > 0:
            key = iv.state.value
            by_state[key] = by_state.get(key, 0.0) + ov
            state_obj[key] = iv.state

    if len(by_state) != 1:
        # Exclude unlabeled gaps and multi-class transition windows to avoid mixed labels.
        return None, 0.0

    key, ov_dur = next(iter(by_state.items()))
    ratio = ov_dur / dur
    if ratio < min_overlap_ratio:
        return None, ratio
    return state_obj[key], ratio


def generate_run_windows(
    manifest: RunManifest,
    *,
    window_s: float = 1.0,
    hop_s: float = 0.5,
    min_label_overlap: float = 0.80,
) -> list[WindowSpec]:
    """Generate aligned cutting-path windows strictly inside common modality bounds."""
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be positive.")

    common_start, common_end = manifest.common_window_s
    if common_end - common_start < window_s:
        return []

    windows: list[WindowSpec] = []
    idx = 0
    cursor = max(common_start, manifest.labels[0].start_s if manifest.labels else common_start)
    max_start = common_end - window_s + 1e-9

    while cursor <= max_start:
        w_start = round(cursor, 6)
        w_end = round(cursor + window_s, 6)
        state, ratio = _resolve_window_label(w_start, w_end, manifest.labels, min_label_overlap)
        if state is not None:
            windows.append(
                WindowSpec(
                    window_id=f"{manifest.machine_config}__{manifest.run_id}__w{idx:05d}",
                    machine_config=manifest.machine_config,
                    run_id=manifest.run_id,
                    start_s=w_start,
                    end_s=w_end,
                    label=state,
                    label_overlap_ratio=round(ratio, 4),
                    tool=manifest.tool,
                    workpiece=manifest.workpiece,
                )
            )
            idx += 1
        cursor += hop_s

    return windows
