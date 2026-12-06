"""Dataset-backed FrameSource replaying real MSM windows, signals, and features (DEV only)."""

from __future__ import annotations

import gc
import json
import threading
from abc import ABC, abstractmethod
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.core.security import RUN_ID_REGEX
from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    FailureType,
    MachineInfo,
    Source,
    StreamFrame,
    SystemEvent,
)
from app.sensor_intelligence.signal_dna import (
    SignalDNAHealthProvider,
    build_default_health_provider,
)
from app.services.faults import FaultService
from app.services.health import HealthProvider, invoke_health_provider
from app.services.inference import InferenceService
from app.services.reconstruction import ReconstructionService
from app.services.recovery import RecoveryService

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
        inference_service: InferenceService | None = None,
        recovery_service: RecoveryService | None = None,
        reconstruction_service: ReconstructionService | None = None,
    ) -> None:
        self._dir = resolve_dataset_dir(data_dir, config=config)
        self._config = config
        self._allowed_splits = tuple(allowed_splits)
        self._health_provider = health_provider or build_default_health_provider()
        self._fault_service = fault_service
        self._inference_service = inference_service or InferenceService()
        self._recovery_service = recovery_service or RecoveryService()
        self._reconstruction_service = (
            reconstruction_service or ReconstructionService.from_model_dir()
        )
        self._lock = threading.RLock()

        import pandas as pd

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

        del feat_df, sig_df, feat_by_wid
        gc.collect()

        ordered_ids = [r["run_id"] for r in self._run_catalog]
        if default_run_id and default_run_id in self._runs:
            self._active_run_id = default_run_id
        elif "dataset16" in self._runs:
            self._active_run_id = "dataset16"
        else:
            self._active_run_id = ordered_ids[0]
        self._seq = 0
        self._current_seq = 0
        self._loop = True

    @property
    def run_id(self) -> str:
        with self._lock:
            return self._active_run_id

    def set_loop(self, enabled: bool) -> None:
        """Enable or disable wrap-around at final run frame."""
        with self._lock:
            self._loop = bool(enabled)

    def at_end(self) -> bool:
        """Return whether non-looping playback has reached and emitted the final frame."""
        with self._lock:
            n = len(self._runs[self._active_run_id])
            return (not self._loop) and self._seq >= n

    def next_hop_seconds(self, seq: int) -> float | None:
        """Return actual recorded timestamp delta (seconds) from `seq` to the next window."""
        with self._lock:
            run_records = self._runs[self._active_run_id]
            n = len(run_records)
            if n <= 1:
                return 0.5 if self._loop else None
            idx = max(0, min(seq, n - 1))
            if idx + 1 < n:
                cur_t = float(run_records[idx]["sig"]["t_start_s"])
                nxt_t = float(run_records[idx + 1]["sig"]["t_start_s"])
                return round(max(0.05, nxt_t - cur_t), 4)
            return 0.5 if self._loop else None

    def current_window_bounds(self) -> tuple[float, float]:
        """Return (t_start_s, t_end_s) for the current frame cursor."""
        with self._lock:
            run_records = self._runs[self._active_run_id]
            rec = run_records[self._current_seq % len(run_records)]
            return float(rec["sig"]["t_start_s"]), float(rec["sig"]["t_end_s"])

    def current_window_meta(self) -> dict[str, Any]:
        """Return availability metadata for the current frame cursor."""
        with self._lock:
            run_records = self._runs[self._active_run_id]
            rec = run_records[self._current_seq % len(run_records)]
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
        with self._lock:
            active_run_id = self._active_run_id
            run_records = self._runs[active_run_id]
            rec = run_records[self._current_seq % len(run_records)]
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
                run_id=active_run_id,
                t_start_s=t_start,
                t_end_s=t_end,
            )
            if faults:
                payload = self._fault_service.apply_to_window_payload(
                    run_id=active_run_id,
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

    def clone_for_session(
        self,
        *,
        fault_service: FaultService | None = None,
        recovery_service: RecoveryService | None = None,
        reconstruction_service: ReconstructionService | None = None,
    ) -> DatasetFrameSource:
        """Create a per-session cursor sharing read-only preloaded datasets without disk I/O."""
        clone = object.__new__(DatasetFrameSource)
        clone._dir = self._dir
        clone._config = self._config
        clone._allowed_splits = self._allowed_splits
        clone._health_provider = self._health_provider
        clone._fault_service = fault_service
        clone._inference_service = self._inference_service
        clone._recovery_service = recovery_service or RecoveryService()
        clone._reconstruction_service = (
            reconstruction_service or self._reconstruction_service.clone_for_session("session")
        )
        clone._lock = threading.RLock()
        clone._runs = self._runs
        clone._run_catalog = self._run_catalog
        clone._active_run_id = (
            "dataset16" if "dataset16" in self._runs else str(self._run_catalog[0]["run_id"])
        )
        clone._seq = 0
        clone._current_seq = 0
        clone._loop = True
        return clone

    def select_run(self, run_id: str) -> None:
        """Switch replay pointer to another run_id and reset cursor to seq=0."""
        if not RUN_ID_REGEX.fullmatch(run_id):
            raise ValueError("Invalid run_id format.")
        with self._lock:
            if run_id not in self._runs:
                raise KeyError("Requested run_id was not found.")
            self._active_run_id = run_id
            self._seq = 0
            self._current_seq = 0

    def _build_frame(self, seq: int, *, advance_recovery: bool = True) -> StreamFrame:
        with self._lock:
            active_run_id = self._active_run_id
            run_records = self._runs[active_run_id]
            idx = max(0, seq) % len(run_records)
            rec = run_records[idx]
        sig = rec["sig"]
        feat = rec["features"]

        t_start = float(sig["t_start_s"])
        t_end = float(sig["t_end_s"])
        wid = str(sig["window_id"])

        active_faults = (
            self._fault_service.active_faults_for_window(
                run_id=active_run_id,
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
        payload: dict[str, Any] = {
            "vibration": json.loads(sig["vibration_json"]),
            "acoustic": json.loads(sig["acoustic_json"]),
            "power": json.loads(sig["power_json"]),
            "mtconnect": json.loads(sig["mtconnect_json"]),
            "features": dict(feat),
            "meta": window_meta,
        }
        if self._fault_service is not None and active_faults:
            payload = self._fault_service.apply_to_window_payload(
                run_id=active_run_id,
                window_id=wid,
                t_start_s=t_start,
                t_end_s=t_end,
                payload=payload,
            )

        eval_meta = payload.get("meta", window_meta)
        eval_features = payload.get("features", feat)
        modalities = invoke_health_provider(
            self._health_provider,
            window_meta=eval_meta,
            features=eval_features,
            active_faults=active_faults,
            signals={
                "vibration": list(payload["vibration"]),
                "acoustic": list(payload["acoustic"]),
                "power": list(payload["power"]),
            },
        )

        bank_sdna = payload.get("sdna")
        if isinstance(bank_sdna, dict) and isinstance(
            self._health_provider, SignalDNAHealthProvider
        ):
            reconciled = []
            for st in modalities:
                sdna_mod = bank_sdna.get(st.modality.value)
                if not isinstance(sdna_mod, dict):
                    reconciled.append(st)
                    continue
                rel = float(sdna_mod["reliability"])
                ft = FailureType(sdna_mod["failure_type"])
                flt = active_faults.get(st.modality)
                if flt is not None and flt.type == FailureType.DROPOUT:
                    ft = FailureType.DROPOUT
                    rel = 0.0
                is_missing = (
                    (not bool(eval_meta.get(f"has_{st.modality.value}", True)))
                    or (ft == FailureType.DROPOUT)
                    or (rel <= 0.01)
                )
                avail = (
                    Availability.MISSING
                    if is_missing
                    else Availability.DEGRADED
                    if (ft != FailureType.NONE or flt is not None)
                    else Availability.OBSERVED
                )
                reconciled.append(
                    st.model_copy(
                        update={
                            "reliability": round(rel, 4),
                            "failure_type": ft,
                            "availability": avail,
                        }
                    )
                )
            modalities = reconciled

        modalities, rec_multipliers, rec_events = self._recovery_service.step_modalities(
            modalities,
            faulted_modalities=set(active_faults.keys()),
            bank_sdna=bank_sdna if isinstance(bank_sdna, dict) else None,
            advance_handshake=advance_recovery,
        )
        ts = BASE_REPLAY_TS + timedelta(seconds=t_start)
        modalities, ghost_status, reveals, reveal_events, ghost_errors = (
            self._reconstruction_service.step_window(
                run_id=active_run_id,
                window_id=wid,
                ts=ts,
                modalities=modalities,
                clean_features=feat,
                active_faults=set(active_faults.keys()),
                advance=advance_recovery,
            )
        )
        if ghost_errors:
            self._recovery_service.record_ghost_errors(ghost_errors)

        inference = self._inference_service.infer_window(
            features=eval_features,
            modalities=modalities,
            recovery_multipliers=rec_multipliers,
            source=Source.REPLAY,
            data_origin=Source.REPLAY,
        )

        gap_note = " [natural_mtc_gap]" if window_meta["natural_mtc_gap"] else ""
        events = [
            SystemEvent(
                ts=ts,
                level=EventLevel.INFO,
                modality=None,
                message=(
                    f"[dataset] {active_run_id} seq={idx} "
                    f"gt={sig['label']} t={t_start:.1f}-{t_end:.1f}s{gap_note}"
                ),
                kind=EventKind.INFO,
            ),
            *rec_events,
            *reveal_events,
        ]
        if inference.trust.abstained and inference.trust.abstain_reason and active_faults:
            events.append(
                SystemEvent(
                    ts=ts,
                    level=EventLevel.WARN,
                    modality=None,
                    message=f"Abstained: {inference.trust.abstain_reason}",
                    kind=EventKind.ABSTAIN,
                )
            )

        frame_observed = not (
            (ghost_status is not None and ghost_status.inferred)
            or any(m.provenance.value == "inferred" for m in inference.modalities)
        )
        return StreamFrame(
            seq=idx,
            ts=ts,
            run_id=active_run_id,
            window_id=wid,
            source=Source.REPLAY,
            data_origin=Source.REPLAY,
            observed=frame_observed,
            machine=MachineInfo(
                id=f"CNC MILL / {self._config.upper()} (dataset)",
                spindle_rpm=float(sig.get("spindle_rpm", 0.0)),
                feed_mm_min=float(sig.get("feed_mm_min", 0.0)),
                tool=str(sig.get("tool", "unknown")),
            ),
            modalities=inference.modalities,
            trust=inference.trust,
            signals={
                "vibration": list(payload["vibration"]),
                "acoustic": list(payload["acoustic"]),
                "power": list(payload["power"]),
                "mtconnect": list(payload["mtconnect"]),
            },
            ghost=ghost_status,
            reconstruction_reveal=reveals,
            events=events,
            latency_ms=inference.latency_ms,
            source_t_start_s=t_start,
            source_t_end_s=t_end,
            next_hop_s=self.next_hop_seconds(idx),
        )

    def refresh_frame(self, seq: int) -> StreamFrame:
        """Recompute frame `seq` in-place under lock without advancing playback cursor."""
        with self._lock:
            return self._build_frame(seq, advance_recovery=False)

    def next_frame(self) -> StreamFrame:
        with self._lock:
            n = len(self._runs[self._active_run_id])
            if (not self._loop) and self._seq >= n:
                self._current_seq = n - 1
                return self.refresh_frame(n - 1)
            cur = self._seq % n
            self._current_seq = cur
            self._seq = ((cur + 1) % n) if self._loop else (cur + 1)
            return self._build_frame(cur, advance_recovery=True)

    def seek(self, seq: int) -> StreamFrame:
        with self._lock:
            n = len(self._runs[self._active_run_id])
            if seq < 0 or seq >= n:
                raise ValueError(f"Seek seq={seq} is out of bounds [0, {n - 1}].")
            self._current_seq = seq
            self._seq = ((seq + 1) % n) if self._loop else min(seq + 1, n)
            return self._build_frame(seq, advance_recovery=True)

    def reset(self) -> StreamFrame:
        with self._lock:
            n = len(self._runs[self._active_run_id])
            self._current_seq = 0
            self._seq = (1 % n) if self._loop else min(1, n)
            return self._build_frame(0, advance_recovery=True)
