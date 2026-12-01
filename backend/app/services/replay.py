from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from app.repositories.models import TarangRepository
from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    FailureType,
    GhostStatus,
    MachineInfo,
    MachineState,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
    Source,
    StreamFrame,
    SystemEvent,
    TrustEnvelope,
)
from app.sensor_intelligence.signal_dna import build_default_health_provider
from app.services.dataset_source import DatasetFrameSource, FrameSource
from app.services.faults import FaultService
from app.services.health import HealthProvider, invoke_health_provider

DEV_ALLOWED_ENVS = {"dev", "development", "test"}
PROD_ENVS = {"prod", "production"}


class DevFrameSource(FrameSource):
    """Synthetic dev/test frame producer emitting schema-valid StreamFrames.

    Strictly forbidden when TARANG_ENV is production; always tags synthetic provenance
    via run_id, window_id, model_version, and event messages while honoring frozen
    Source.REPLAY contract values.
    """

    RUN_ID = "synthetic_dev-vm20i-r07"
    MODEL_VERSION = "tarang-0.1.0-synthetic_dev"
    MACHINE = MachineInfo(
        id="CNC MILL / VM20i (synthetic_dev)",
        spindle_rpm=8200.0,
        feed_mm_min=1200.0,
        tool="T04 · 12mm Carbide Endmill",
    )

    def __init__(self, tarang_env: str) -> None:
        env_norm = tarang_env.strip().lower()
        if env_norm in PROD_ENVS or env_norm not in DEV_ALLOWED_ENVS:
            raise RuntimeError(
                f"DevFrameSource is disabled when TARANG_ENV={tarang_env!r}; "
                "requires explicit dev/development/test environment."
            )
        self._seq = 0
        self._run_id = self.RUN_ID

    @property
    def run_id(self) -> str:
        return self._run_id

    @run_id.setter
    def run_id(self, value: str) -> None:
        self._run_id = value

    def _wave(self, offset: int, amp: float, freq: float, bias: float = 0.0) -> list[float]:
        return [
            round(bias + amp * math.sin(2.0 * math.pi * freq * (i + offset) / 32.0), 4)
            for i in range(32)
        ]

    def _build_frame(self, seq: int) -> StreamFrame:
        ts = datetime.now(timezone.utc)
        modalities = [
            ModalityStatus(
                modality=Modality.VIBRATION,
                availability=Availability.OBSERVED,
                reliability=0.96,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.42,
            ),
            ModalityStatus(
                modality=Modality.ACOUSTIC,
                availability=Availability.OBSERVED,
                reliability=0.94,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.34,
            ),
            ModalityStatus(
                modality=Modality.POWER,
                availability=Availability.OBSERVED,
                reliability=0.95,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.24,
            ),
            ModalityStatus(
                modality=Modality.MTCONNECT,
                availability=Availability.OBSERVED,
                reliability=1.0,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.0,
            ),
        ]
        trust = TrustEnvelope(
            state=MachineState.NORMAL,
            probs={
                MachineState.NORMAL: 0.942,
                MachineState.ABNORMAL: 0.041,
                MachineState.DEFECTIVE_TOOL: 0.017,
            },
            confidence=0.942,
            uncertainty=0.07,
            abstained=False,
            abstain_reason=None,
            observed_count=3,
            inferred_count=0,
            model_version=self.MODEL_VERSION,
            data_origin=Source.REPLAY,
        )
        events = [
            SystemEvent(
                ts=ts,
                level=EventLevel.INFO,
                modality=None,
                message=f"[synthetic_dev] Replay frame seq={seq} synchronized",
                kind=EventKind.INFO,
            )
        ]
        return StreamFrame(
            seq=seq,
            ts=ts,
            run_id=self._run_id,
            window_id=f"{self._run_id}-{seq:06d}",
            source=Source.REPLAY,
            data_origin=Source.REPLAY,
            machine=self.MACHINE,
            modalities=modalities,
            trust=trust,
            signals={
                "vibration": self._wave(seq, 0.85, 2.5),
                "acoustic": self._wave(seq, 1.4, 1.8, bias=48.0),
                "power": self._wave(seq, 220.0, 1.2, bias=2450.0),
                "mtconnect": [1200.0 for _ in range(32)],
            },
            ghost=GhostStatus(modality=Modality.VIBRATION, inferred=False, uncertainty=0.07),
            events=events,
        )

    def next_frame(self) -> StreamFrame:
        frame = self._build_frame(self._seq)
        self._seq += 1
        return frame

    def seek(self, seq: int) -> StreamFrame:
        self._seq = max(0, seq)
        return self._build_frame(self._seq)

    def reset(self) -> StreamFrame:
        self._seq = 0
        return self._build_frame(0)


class ReplayService:
    """Manage replay stream execution, playback controls, and snapshot persistence."""

    def __init__(
        self,
        source: FrameSource | None,
        repository: TarangRepository | None = None,
        health_provider: HealthProvider | None = None,
        fault_service: FaultService | None = None,
        base_interval_s: float = 0.05,
    ) -> None:
        self._source = source
        self._repository = repository
        self._health_provider = health_provider or build_default_health_provider()
        self._fault_service = fault_service or FaultService(repository=repository)
        self._base_interval_s = max(0.01, base_interval_s)
        self._speed = 1.0
        self._running = True
        self._current: StreamFrame | None = None
        self._weight_history: list[dict[str, Any]] = []

        if self._source is not None:
            if self._repository is not None and isinstance(self._source, DevFrameSource):
                self._repository.seed_dev_defaults(
                    machine=DevFrameSource.MACHINE,
                    run_id=DevFrameSource.RUN_ID,
                    run_label="VM20i Run r07 — synthetic_dev stub",
                    model_version=DevFrameSource.MODEL_VERSION,
                )
            elif self._repository is not None and isinstance(self._source, DatasetFrameSource):
                self._repository.seed_dataset_runs(
                    machine=self._source.machine_info,
                    runs=self._source.list_runs(),
                    model_version=DatasetFrameSource.MODEL_VERSION,
                )
            self.step_frame()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def interval_seconds(self) -> float:
        return max(0.01, self._base_interval_s / max(0.1, self._speed))

    def _require_source(self) -> FrameSource:
        if self._source is None:
            raise RuntimeError(
                "No replay FrameSource is available in this environment "
                "(DevFrameSource disabled in prod; DatasetFrameSource not yet mounted)."
            )
        return self._source

    def _record(self, frame: StreamFrame) -> StreamFrame:
        self._current = frame
        weights = {m.modality.value: m.weight for m in frame.modalities}
        self._weight_history.append(
            {
                "seq": frame.seq,
                "ts": frame.ts.isoformat(),
                "weights": weights,
            }
        )
        self._weight_history = self._weight_history[-60:]
        if self._repository is not None:
            self._repository.record_frame(frame)
        return frame

    def start(self, run_id: str | None = None, speed: float = 1.0) -> StreamFrame:
        source = self._require_source()
        if run_id and isinstance(source, DevFrameSource):
            source.run_id = run_id
        elif run_id and isinstance(source, DatasetFrameSource):
            source.select_run(run_id)
        self._speed = max(0.1, speed)
        self._running = True
        return self._record(source.reset())

    def pause(self) -> dict[str, Any]:
        self._require_source()
        self._running = False
        return {"paused": True, "seq": self._current.seq if self._current else 0}

    def resume(self) -> dict[str, Any]:
        self._require_source()
        self._running = True
        return {"paused": False, "seq": self._current.seq if self._current else 0}

    def seek(self, seq: int) -> StreamFrame:
        source = self._require_source()
        return self._record(source.seek(seq))

    def step_frame(self) -> StreamFrame:
        source = self._require_source()
        return self._record(source.next_frame())

    def current_frame(self) -> StreamFrame:
        self._require_source()
        if self._current is None:
            return self.step_frame()
        return self._current

    def get_machines(self) -> list[MachineInfo]:
        if self._repository is not None:
            rows = self._repository.list_machines()
            if rows:
                return rows
        frame = self.current_frame()
        return [frame.machine]

    def get_runs(self) -> list[dict[str, Any]]:
        source = self._require_source()
        if isinstance(source, DatasetFrameSource):
            return source.list_runs()
        if self._repository is not None:
            rows = self._repository.list_runs()
            if rows:
                return rows
        frame = self.current_frame()
        return [
            {
                "run_id": frame.run_id,
                "machine_id": frame.machine.id,
                "label": frame.run_id,
                "split": "test",
                "data_origin": frame.data_origin.value,
                "synthetic_dev": "synthetic_dev" in frame.run_id,
                "duration_s": 180.0,
                "window_count": 120,
            }
        ]

    def get_sensors_health(
        self, *, provider: HealthProvider | None = None
    ) -> list[ModalityStatus]:
        frame = self.current_frame()
        if isinstance(self._source, DatasetFrameSource):
            t_start_s, t_end_s = self._source.current_window_bounds()
            window_meta = self._source.current_window_meta()
            features = None
            signals = self._source.current_window_signals()
        else:
            t_start_s = float(frame.seq) * 0.5
            t_end_s = t_start_s + 1.0
            window_meta = {
                "has_vibration": any(
                    m.modality == Modality.VIBRATION and m.availability != Availability.MISSING
                    for m in frame.modalities
                ),
                "has_acoustic": any(
                    m.modality == Modality.ACOUSTIC and m.availability != Availability.MISSING
                    for m in frame.modalities
                ),
                "has_power": any(
                    m.modality == Modality.POWER and m.availability != Availability.MISSING
                    for m in frame.modalities
                ),
                "has_mtconnect": any(
                    m.modality == Modality.MTCONNECT and m.availability != Availability.MISSING
                    for m in frame.modalities
                ),
            }
            features = None
            signals = {
                k: list(frame.signals[k])
                for k in ("vibration", "acoustic", "power")
                if k in frame.signals
            }
        active_faults = self._fault_service.active_faults_for_window(
            run_id=frame.run_id,
            t_start_s=t_start_s,
            t_end_s=t_end_s,
        )
        hp = provider or self._health_provider
        return invoke_health_provider(
            hp,
            window_meta=window_meta,
            features=features,
            active_faults=active_faults,
            signals=signals,
        )

    def get_fusion_weights(self) -> dict[str, Any]:
        frame = self.current_frame()
        return {
            "weights": {m.modality.value: m.weight for m in frame.modalities},
            "history": list(self._weight_history),
        }

    def get_trust_latest(self) -> TrustEnvelope:
        return self.current_frame().trust

    def get_events(self, limit: int = 50) -> list[SystemEvent]:
        self._require_source()
        if self._repository is not None:
            rows = self._repository.list_events(limit=limit)
            if rows:
                return rows
        return self.current_frame().events[:limit]
