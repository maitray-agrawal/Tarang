"""Dataset-backed FrameSource replaying real MSM windows, signals, and features (DEV only)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.security import RUN_ID_REGEX
from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    MachineInfo,
    MachineState,
    Modality,
    Source,
    StreamFrame,
    SystemEvent,
    TrustEnvelope,
)
from app.sensor_intelligence.signal_dna import build_default_health_provider
from app.services.faults import FaultService
from app.services.health import HealthProvider, invoke_health_provider

BASE_REPLAY_TS = datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc)
BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class FrameSource(ABC):
    """Interface for deterministic replay frame producers."""

    @abstractmethod
    def next_frame(self) -> StreamFrame:
        """Advance and return the next synchronized StreamFrame."""

    @abstractmethod
    def seek(self, seq: int) -> StreamFrame:
        """Seek directly to sequence index and return the StreamFrame."""

    @abstractmethod
    def reset(self) -> StreamFrame:
        """Reset playback cursor to seq=0 and return the initial StreamFrame."""


def resolve_dataset_dir(data_dir: str | Path | None = None, config: str = "imi_vm20i") -> Path:
    """Resolve processed data directory, falling back cleanly to committed demo_data."""
    if data_dir is not None and str(data_dir).strip():
        p = Path(data_dir)
        candidates = [p if p.is_absolute() else (REPO_ROOT / p)]
    else:
        candidates = [
            REPO_ROOT / "data" / "processed",
            REPO_ROOT / "data" / "processed" / "demo",
            BACKEND_DIR / "demo_data",
            Path.cwd() / "data" / "processed",
            Path.cwd() / "data" / "processed" / "demo",
            Path.cwd() / "demo_data",
        ]
    for cand in candidates:
        feat = cand / f"features_{config}.parquet"
        sig = cand / f"signal_store_{config}.parquet"
        if feat.exists() and sig.exists():
            return cand
    raise FileNotFoundError(
        f"DatasetFrameSource requires features_{config}.parquet and "
        f"signal_store_{config}.parquet; checked {[str(c) for c in candidates]}"
    )


class DatasetFrameSource(FrameSource):
    """Deterministic FrameSource iterating real processed windows and downsampled UI signals.

    Strictly loads only ``allowed_splits`` (default ``('train', 'val')``) so held-out outer
    test runs remain sealed during replay development.
    """

    DATA_ORIGIN_LABEL = "dataset"
    MODEL_VERSION = "tarang-dataset-availability-only"

    def __init__(
        self,
        *,
        data_dir: str | Path | None = None,
        config: str = "imi_vm20i",
        allowed_splits: tuple[str, ...] = ("train", "val"),
        default_run_id: str | None = None,
        health_provider: HealthProvider | None = None,
        fault_service: FaultService | None = None,
    ) -> None:
        self._dir = resolve_dataset_dir(data_dir, config=config)
        self._config = config
        self._allowed_splits = tuple(allowed_splits)
        self._health_provider = health_provider or build_default_health_provider()
        self._fault_service = fault_service

        feat_df = pd.read_parquet(self._dir / f"features_{config}.parquet")
        sig_df = pd.read_parquet(self._dir / f"signal_store_{config}.parquet")

        feat_df = feat_df[feat_df["split"].isin(self._allowed_splits)].copy()
        sig_df = sig_df[sig_df["split"].isin(self._allowed_splits)].copy()
        if feat_df.empty or sig_df.empty:
            raise ValueError(
                f"No dataset rows found under {self._dir} for splits={self._allowed_splits}"
            )

        feat_by_wid = feat_df.set_index("window_id", drop=False)
        sig_df = sig_df.sort_values(["run_id", "seq", "t_start_s"]).reset_index(drop=True)

        self._runs: dict[str, list[dict[str, Any]]] = {}
        self._run_catalog: list[dict[str, Any]] = []

        for run_id, grp in sig_df.groupby("run_id", sort=True):
            rid = str(run_id)
            records: list[dict[str, Any]] = []
            cls_counter: Counter[str] = Counter()
            for row in grp.to_dict(orient="records"):
                wid = str(row["window_id"])
                f_row = feat_by_wid.loc[wid].to_dict() if wid in feat_by_wid.index else {}
                cls_counter[str(row["label"])] += 1
                records.append(
                    {
                        "sig": row,
                        "features": f_row,
                    }
                )
            if not records:
                continue
            self._runs[rid] = records
            t_min = float(min(r["sig"]["t_start_s"] for r in records))
            t_max = float(max(r["sig"]["t_end_s"] for r in records))
            majority_label = cls_counter.most_common(1)[0][0]
            self._run_catalog.append(
                {
                    "run_id": rid,
                    "machine_id": f"CNC MILL / {config.upper()} (dataset)",
                    "label": f"{rid} — {majority_label} ({dict(sorted(cls_counter.items()))})",
                    "ground_truth_label": majority_label,
                    "class_counts": dict(sorted(cls_counter.items())),
                    "split": str(records[0]["sig"]["split"]),
                    "data_origin": Source.REPLAY.value,
                    "dataset_origin": self.DATA_ORIGIN_LABEL,
                    "synthetic_dev": False,
                    "duration_s": round(t_max - t_min, 3),
                    "window_count": len(records),
                }
            )

        if not self._runs:
            raise ValueError("No replayable dataset runs constructed from signal store.")

        ordered_ids = [r["run_id"] for r in self._run_catalog]
        if default_run_id and default_run_id in self._runs:
            self._active_run_id = default_run_id
        elif "dataset16" in self._runs:
            self._active_run_id = "dataset16"
        else:
            self._active_run_id = ordered_ids[0]
        self._seq = 0

    @property
    def run_id(self) -> str:
        return self._active_run_id

    def current_window_bounds(self) -> tuple[float, float]:
        """Return (t_start_s, t_end_s) for the current frame cursor."""
        run_records = self._runs[self._active_run_id]
        rec = run_records[self._seq % len(run_records)]
        return float(rec["sig"]["t_start_s"]), float(rec["sig"]["t_end_s"])

    def current_window_meta(self) -> dict[str, Any]:
        """Return availability metadata for the current frame cursor."""
        run_records = self._runs[self._active_run_id]
        rec = run_records[self._seq % len(run_records)]
        feat = rec["features"]
        sig = rec["sig"]
        return {
            "has_vibration": bool(feat.get("has_vibration", True)),
            "has_acoustic": bool(feat.get("has_acoustic", True)),
            "has_power": bool(feat.get("has_power", True)),
            "has_mtconnect": bool(feat.get("has_mtconnect", True)),
            "natural_mtc_gap": bool(sig.get("natural_mtc_gap", False)),
        }

    def current_window_signals(self) -> dict[str, list[float]]:
        """Return active 32-pt signals (with any injected faults applied) for current window."""
        run_records = self._runs[self._active_run_id]
        rec = run_records[self._seq % len(run_records)]
        sig = rec["sig"]
        feat = rec["features"]
        t_start = float(sig["t_start_s"])
        t_end = float(sig["t_end_s"])
        wid = str(sig["window_id"])
        payload: dict[str, Any] = {
            "vibration": json.loads(sig["vibration_json"]),
            "acoustic": json.loads(sig["acoustic_json"]),
            "power": json.loads(sig["power_json"]),
            "mtconnect": json.loads(sig["mtconnect_json"]),
            "features": dict(feat),
            "meta": self.current_window_meta(),
        }
        if self._fault_service is not None:
            faults = self._fault_service.active_faults_for_window(
                run_id=self._active_run_id,
                t_start_s=t_start,
                t_end_s=t_end,
            )
            if faults:
                payload = self._fault_service.apply_to_window_payload(
                    run_id=self._active_run_id,
                    window_id=wid,
                    t_start_s=t_start,
                    t_end_s=t_end,
                    payload=payload,
                )
        return {
            "vibration": list(payload["vibration"]),
            "acoustic": list(payload["acoustic"]),
            "power": list(payload["power"]),
        }

    @property
    def machine_info(self) -> MachineInfo:
        rec = self._runs[self._active_run_id][0]["sig"]
        return MachineInfo(
            id=f"CNC MILL / {self._config.upper()} (dataset)",
            spindle_rpm=float(rec.get("spindle_rpm", 0.0)),
            feed_mm_min=float(rec.get("feed_mm_min", 0.0)),
            tool=str(rec.get("tool", "unknown")),
        )

    def list_runs(self) -> list[dict[str, Any]]:
        """Return ordered catalog of real DEV runs with ground-truth label summaries."""
        return list(self._run_catalog)

    def clone_for_session(self, *, fault_service: FaultService | None = None) -> DatasetFrameSource:
        """Create a per-session cursor sharing read-only preloaded datasets without disk I/O."""
        clone = object.__new__(DatasetFrameSource)
        clone._dir = self._dir
        clone._config = self._config
        clone._allowed_splits = self._allowed_splits
        clone._health_provider = self._health_provider
        clone._fault_service = fault_service
        clone._runs = self._runs
        clone._run_catalog = self._run_catalog
        clone._active_run_id = (
            "dataset16" if "dataset16" in self._runs else str(self._run_catalog[0]["run_id"])
        )
        clone._seq = 0
        return clone

    def select_run(self, run_id: str) -> None:
        """Switch replay pointer to another run_id and reset cursor to seq=0."""
        if not RUN_ID_REGEX.fullmatch(run_id):
            raise ValueError("Invalid run_id format.")
        if run_id not in self._runs:
            raise KeyError("Requested run_id was not found.")
        self._active_run_id = run_id
        self._seq = 0

    def _build_frame(self, seq: int) -> StreamFrame:
        run_records = self._runs[self._active_run_id]
        idx = max(0, seq) % len(run_records)
        rec = run_records[idx]
        sig = rec["sig"]
        feat = rec["features"]

        t_start = float(sig["t_start_s"])
        t_end = float(sig["t_end_s"])
        wid = str(sig["window_id"])

        active_faults = (
            self._fault_service.active_faults_for_window(
                run_id=self._active_run_id,
                t_start_s=t_start,
                t_end_s=t_end,
            )
            if self._fault_service is not None
            else {}
        )

        window_meta = {
            "has_vibration": bool(feat.get("has_vibration", True)),
            "has_acoustic": bool(feat.get("has_acoustic", True)),
            "has_power": bool(feat.get("has_power", True)),
            "has_mtconnect": bool(feat.get("has_mtconnect", True)),
            "natural_mtc_gap": bool(sig.get("natural_mtc_gap", False)),
        }
        payload = {
            "vibration": json.loads(sig["vibration_json"]),
            "acoustic": json.loads(sig["acoustic_json"]),
            "power": json.loads(sig["power_json"]),
            "mtconnect": json.loads(sig["mtconnect_json"]),
            "features": dict(feat),
            "meta": window_meta,
        }
        if self._fault_service is not None and active_faults:
            payload = self._fault_service.apply_to_window_payload(
                run_id=self._active_run_id,
                window_id=wid,
                t_start_s=t_start,
                t_end_s=t_end,
                payload=payload,
            )

        modalities = invoke_health_provider(
            self._health_provider,
            window_meta=payload.get("meta", window_meta),
            features=payload.get("features", feat),
            active_faults=active_faults,
            signals={
                "vibration": list(payload["vibration"]),
                "acoustic": list(payload["acoustic"]),
                "power": list(payload["power"]),
            },
        )
        observed_cnt = sum(
            1
            for m in modalities
            if m.modality != Modality.MTCONNECT and m.availability != Availability.MISSING
        )
        # Honest availability-only TrustEnvelope until trained ML fusion is loaded:
        # abstain with uniform prior rather than echoing ground truth or faking confidence.
        uniform_prob = round(1.0 / 3.0, 4)
        trust = TrustEnvelope(
            state=MachineState.NORMAL,
            probs={
                MachineState.NORMAL: round(1.0 - 2.0 * uniform_prob, 4),
                MachineState.ABNORMAL: uniform_prob,
                MachineState.DEFECTIVE_TOOL: uniform_prob,
            },
            confidence=round(1.0 - 2.0 * uniform_prob, 4),
            uncertainty=1.0,
            abstained=True,
            abstain_reason="Availability-only dataset replay (no fusion model loaded yet)",
            observed_count=observed_cnt,
            inferred_count=0,
            model_version=self.MODEL_VERSION,
            data_origin=Source.REPLAY,
        )

        ts = BASE_REPLAY_TS + timedelta(seconds=t_start)
        gap_note = " [natural_mtc_gap]" if window_meta["natural_mtc_gap"] else ""
        events = [
            SystemEvent(
                ts=ts,
                level=EventLevel.INFO,
                modality=None,
                message=(
                    f"[dataset] {self._active_run_id} seq={idx} "
                    f"gt={sig['label']} t={t_start:.1f}-{t_end:.1f}s{gap_note}"
                ),
                kind=EventKind.INFO,
            )
        ]

        return StreamFrame(
            seq=idx,
            ts=ts,
            run_id=self._active_run_id,
            window_id=wid,
            source=Source.REPLAY,
            data_origin=Source.REPLAY,
            machine=MachineInfo(
                id=f"CNC MILL / {self._config.upper()} (dataset)",
                spindle_rpm=float(sig.get("spindle_rpm", 0.0)),
                feed_mm_min=float(sig.get("feed_mm_min", 0.0)),
                tool=str(sig.get("tool", "unknown")),
            ),
            modalities=modalities,
            trust=trust,
            signals={
                "vibration": list(payload["vibration"]),
                "acoustic": list(payload["acoustic"]),
                "power": list(payload["power"]),
                "mtconnect": list(payload["mtconnect"]),
            },
            ghost=None,
            events=events,
        )

    def next_frame(self) -> StreamFrame:
        frame = self._build_frame(self._seq)
        self._seq = (self._seq + 1) % len(self._runs[self._active_run_id])
        return frame

    def seek(self, seq: int) -> StreamFrame:
        n = len(self._runs[self._active_run_id])
        if seq < 0 or seq >= n:
            raise ValueError(f"Seek seq={seq} is out of bounds [0, {n - 1}].")
        self._seq = seq
        return self._build_frame(self._seq)

    def reset(self) -> StreamFrame:
        self._seq = 0
        return self._build_frame(0)
