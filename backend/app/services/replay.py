from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.security import RUN_ID_REGEX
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
from app.services.inference import _normalize_weights
from app.services.reconstruction import ReconstructionService
from app.services.recovery import RecoveryService

DEV_ALLOWED_ENVS = {"dev", "development", "test"}
PROD_ENVS = {"prod", "production"}
BASE_DEV_TS = datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc)
NOMINAL_HOP_S = 0.5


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
        self._lock = threading.RLock()
        self._seq = 0
        self._current_seq = 0
        self._loop = True
        self._run_id = self.RUN_ID

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def at_end(self) -> bool:
        with self._lock:
            return (not self._loop) and self._seq >= 120

    @property
    def run_id(self) -> str:
        with self._lock:
            return self._run_id

    @run_id.setter
    def run_id(self, value: str) -> None:
        with self._lock:
            self._run_id = value

    def _wave(self, offset: int, amp: float, freq: float, bias: float = 0.0) -> list[float]:
        return [
            round(bias + amp * math.sin(2.0 * math.pi * freq * (i + offset) / 32.0), 4)
            for i in range(32)
        ]

    def _build_frame(self, seq: int) -> StreamFrame:
        t_start = round(float(seq) * NOMINAL_HOP_S, 4)
        t_end = round(t_start + 1.0, 4)
        ts = BASE_DEV_TS + timedelta(seconds=t_start)
        next_hop = NOMINAL_HOP_S if (self._loop or seq < 119) else None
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
            source_t_start_s=t_start,
            source_t_end_s=t_end,
            next_hop_s=next_hop,
        )

    def refresh_frame(self, seq: int) -> StreamFrame:
        with self._lock:
            return self._build_frame(seq)

    def next_frame(self) -> StreamFrame:
        with self._lock:
            if (not self._loop) and self._seq >= 120:
                self._current_seq = 119
                return self._build_frame(119)
            cur = self._seq % 120
            self._current_seq = cur
            self._seq = ((cur + 1) % 120) if self._loop else (cur + 1)
            return self._build_frame(cur)

    def seek(self, seq: int) -> StreamFrame:
        with self._lock:
            if seq < 0 or seq >= 120:
                raise ValueError(f"Seek seq={seq} is out of bounds [0, 119].")
            self._current_seq = seq
            self._seq = ((seq + 1) % 120) if self._loop else min(seq + 1, 120)
            return self._build_frame(seq)

    def reset(self) -> StreamFrame:
        with self._lock:
            self._current_seq = 0
            self._seq = 1
            return self._build_frame(0)


class ReplayService:
    """Manage replay stream execution, playback controls, and snapshot persistence."""

    def __init__(
        self,
        source: FrameSource | None,
        repository: TarangRepository | None = None,
        health_provider: HealthProvider | None = None,
        fault_service: FaultService | None = None,
        recovery_service: RecoveryService | None = None,
        reconstruction_service: ReconstructionService | None = None,
        base_interval_s: float = NOMINAL_HOP_S,
        *,
        session_id: str = "default",
        seed_on_init: bool = True,
    ) -> None:
        self._source = source
        self._repository = repository
        self._health_provider = health_provider or build_default_health_provider()
        self._fault_service = fault_service or FaultService(
            repository=repository, session_id=session_id
        )
        self._recovery_service = recovery_service or RecoveryService(session_id=session_id)
        if reconstruction_service is not None:
            self._reconstruction_service = reconstruction_service
        elif isinstance(source, DatasetFrameSource):
            self._reconstruction_service = source._reconstruction_service
        else:
            self._reconstruction_service = ReconstructionService.from_model_dir(
                session_id=session_id
            )
        self._lock = threading.RLock()
        self._base_interval_s = max(0.01, base_interval_s)
        self._session_id = session_id
        self._speed = 1.0
        self._loop = True
        self._running = True
        self._state_version = 0
        self._current: StreamFrame | None = None
        self._weight_history: list[dict[str, Any]] = []

        if self._source is not None:
            if (
                seed_on_init
                and self._repository is not None
                and isinstance(self._source, DevFrameSource)
            ):
                self._repository.seed_dev_defaults(
                    machine=DevFrameSource.MACHINE,
                    run_id=DevFrameSource.RUN_ID,
                    run_label="VM20i Run r07 — synthetic_dev stub",
                    model_version=DevFrameSource.MODEL_VERSION,
                )
            elif (
                seed_on_init
                and self._repository is not None
                and isinstance(self._source, DatasetFrameSource)
            ):
                self._repository.seed_dataset_runs(
                    machine=self._source.machine_info,
                    runs=self._source.list_runs(),
                    model_version=DatasetFrameSource.MODEL_VERSION,
                )
            self.step_frame()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def speed(self) -> float:
        with self._lock:
            return self._speed

    @property
    def loop(self) -> bool:
        with self._lock:
            return self._loop

    @property
    def state_version(self) -> int:
        with self._lock:
            return self._state_version

    @property
    def interval_seconds(self) -> float:
        with self._lock:
            cur = self._current
            hop = (
                float(cur.next_hop_s)
                if (cur is not None and cur.next_hop_s is not None)
                else self._base_interval_s
            )
            return max(0.01, hop / max(0.1, self._speed))

    def _require_source(self) -> FrameSource:
        if self._source is None:
            raise RuntimeError(
                "No replay FrameSource is available in this environment "
                "(DevFrameSource disabled in prod; DatasetFrameSource not yet mounted)."
            )
        return self._source

    @property
    def fault_service(self) -> FaultService:
        """Return the isolated FaultService bound to this session."""
        return self._fault_service

    @property
    def recovery_service(self) -> RecoveryService:
        """Return the isolated RecoveryService bound to this session."""
        return self._recovery_service

    @property
    def reconstruction_service(self) -> ReconstructionService:
        """Return the isolated ReconstructionService bound to this session."""
        return self._reconstruction_service

    def _apply_dev_overlay(
        self, frame: StreamFrame, *, advance_recovery: bool
    ) -> StreamFrame:
        """Apply session faults & recovery state onto synthetic DevFrameSource frames."""
        t_start = float(frame.seq) * 0.5
        t_end = t_start + 1.0
        active_faults = self._fault_service.active_faults_for_window(
            run_id=frame.run_id,
            t_start_s=t_start,
            t_end_s=t_end,
        )
        window_meta = {
            "has_vibration": True,
            "has_acoustic": True,
            "has_power": True,
            "has_mtconnect": True,
        }
        modalities = invoke_health_provider(
            self._health_provider,
            window_meta=window_meta,
            features=None,
            active_faults=active_faults,
            signals={
                k: list(frame.signals[k])
                for k in ("vibration", "acoustic", "power")
                if k in frame.signals
            },
        )
        modalities, mults, rec_events = self._recovery_service.step_modalities(
            modalities,
            faulted_modalities=set(active_faults.keys()),
            advance_handshake=advance_recovery,
        )
        raw_w = {
            m.modality: (
                float(m.reliability * mults.get(m.modality, 1.0))
                if (
                    m.availability != Availability.MISSING
                    and mults.get(m.modality, 1.0) > 0.0
                    and m.recovery_phase not in {RecoveryPhase.FAILED, RecoveryPhase.PROBATION}
                )
                else 0.0
            )
            for m in modalities
            if m.modality != Modality.MTCONNECT
        }
        norm_w = _normalize_weights(raw_w)
        weighted = [
            m.model_copy(update={"weight": norm_w.get(m.modality, 0.0)}) for m in modalities
        ]
        observed_cnt = sum(
            1
            for m in weighted
            if m.modality != Modality.MTCONNECT and m.availability != Availability.MISSING
        )
        trust = frame.trust.model_copy(
            update={
                "observed_count": observed_cnt,
                "abstained": observed_cnt < 2 or frame.trust.abstained,
            }
        )
        return frame.model_copy(
            update={
                "modalities": weighted,
                "trust": trust,
                "events": [*frame.events, *rec_events],
            }
        )

    def _record(self, frame: StreamFrame) -> StreamFrame:
        synced = frame.model_copy(
            update={
                "replay_speed": self._speed,
                "replay_paused": not self._running,
                "replay_loop": self._loop,
            }
        )
        self._current = synced
        self._state_version += 1
        weights = {m.modality.value: m.weight for m in synced.modalities}
        self._weight_history.append(
            {
                "seq": synced.seq,
                "ts": synced.ts.isoformat(),
                "weights": weights,
            }
        )
        self._weight_history = self._weight_history[-60:]
        if self._repository is not None:
            self._repository.record_frame(synced, session_id=self._session_id)
        return synced

    def start(
        self,
        run_id: str | None = None,
        speed: float = 1.0,
        loop: bool | None = None,
    ) -> StreamFrame:
        with self._lock:
            source = self._require_source()
            if loop is not None:
                self._loop = bool(loop)
                if hasattr(source, "set_loop"):
                    source.set_loop(self._loop)
            if run_id is not None:
                if not RUN_ID_REGEX.fullmatch(run_id):
                    raise ValueError("Invalid run_id format.")
                if isinstance(source, DevFrameSource):
                    if run_id != source.RUN_ID:
                        raise KeyError("Requested run_id was not found.")
                    source.run_id = run_id
                elif isinstance(source, DatasetFrameSource):
                    source.select_run(run_id)
            self._speed = max(0.25, min(8.0, float(speed)))
            self._running = True
            target_run = (
                run_id
                if run_id is not None
                else (
                    source.run_id
                    if isinstance(source, DatasetFrameSource)
                    else DevFrameSource.RUN_ID
                )
            )
            for mod in (Modality.VIBRATION, Modality.ACOUSTIC, Modality.POWER):
                if not self._fault_service.has_active_fault_for_modality(
                    mod, run_id=target_run
                ):
                    self._recovery_service.reset_modality(mod)
            self._reconstruction_service.reset_run(target_run)
            frame = source.reset()
            if isinstance(source, DevFrameSource):
                frame = self._apply_dev_overlay(frame, advance_recovery=True)
            return self._record(frame)

    def set_speed(self, speed: float) -> dict[str, Any]:
        """Update playback speed multiplier without resetting replay cursor."""
        with self._lock:
            self._require_source()
            self._speed = max(0.25, min(8.0, float(speed)))
            if self._current is not None:
                self._current = self._current.model_copy(update={"replay_speed": self._speed})
            self._state_version += 1
            return {
                "speed": self._speed,
                "seq": self._current.seq if self._current else 0,
                "interval_seconds": self.interval_seconds,
            }

    def set_loop(self, loop: bool) -> dict[str, Any]:
        """Enable or disable wrap-around looping at the final frame."""
        with self._lock:
            source = self._require_source()
            self._loop = bool(loop)
            if hasattr(source, "set_loop"):
                source.set_loop(self._loop)
            if self._current is not None:
                next_hop = (
                    source.next_hop_seconds(self._current.seq)
                    if isinstance(source, DatasetFrameSource)
                    else (NOMINAL_HOP_S if (self._loop or self._current.seq < 119) else None)
                )
                self._current = self._current.model_copy(
                    update={"replay_loop": self._loop, "next_hop_s": next_hop}
                )
            self._state_version += 1
            return {
                "loop": self._loop,
                "seq": self._current.seq if self._current else 0,
            }

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._require_source()
            self._running = False
            if self._current is not None:
                self._current = self._current.model_copy(update={"replay_paused": True})
            self._state_version += 1
            return {"paused": True, "seq": self._current.seq if self._current else 0}

    def resume(self) -> dict[str, Any]:
        with self._lock:
            source = self._require_source()
            if hasattr(source, "at_end") and source.at_end():
                self._running = False
            else:
                self._running = True
            if self._current is not None:
                self._current = self._current.model_copy(
                    update={"replay_paused": not self._running}
                )
            self._state_version += 1
            return {"paused": not self._running, "seq": self._current.seq if self._current else 0}

    def seek(self, seq: int) -> StreamFrame:
        with self._lock:
            source = self._require_source()
            frame = source.seek(seq)
            if isinstance(source, DevFrameSource):
                frame = self._apply_dev_overlay(frame, advance_recovery=True)
            return self._record(frame)

    def step_frame(self) -> StreamFrame:
        with self._lock:
            source = self._require_source()
            if hasattr(source, "at_end") and source.at_end() and self._current is not None:
                self._running = False
                self._current = self._current.model_copy(update={"replay_paused": True})
                self._state_version += 1
                return self._current
            frame = source.next_frame()
            if isinstance(source, DevFrameSource):
                frame = self._apply_dev_overlay(frame, advance_recovery=True)
            if hasattr(source, "at_end") and source.at_end():
                self._running = False
            return self._record(frame)

    def refresh_current_frame(self) -> StreamFrame:
        """Recompute current frame in-place so active faults & recovery phase take effect."""
        with self._lock:
            source = self._require_source()
            if self._current is None:
                return self.step_frame()
            if isinstance(source, DatasetFrameSource):
                frame = source.refresh_frame(self._current.seq)
            elif isinstance(source, DevFrameSource):
                frame = self._apply_dev_overlay(
                    source.refresh_frame(self._current.seq), advance_recovery=False
                )
            else:
                frame = self._current
            return self._record(frame)

    def current_frame(self) -> StreamFrame:
        with self._lock:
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
        if provider is None or provider is self._health_provider:
            return list(frame.modalities)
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
        return invoke_health_provider(
            provider,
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
            rows = self._repository.list_events(limit=limit, session_id=self._session_id)
            if rows:
                return rows
        return self.current_frame().events[:limit]


class SessionReplayManager:
    """Bounded per-session replay & fault state isolation manager (LRU cap=8, idle eviction)."""

    def __init__(
        self,
        *,
        default_replay: ReplayService,
        tarang_env: str,
        max_sessions: int = 8,
        idle_ttl_s: float = 300.0,
    ) -> None:
        self._default_replay = default_replay
        self._tarang_env = tarang_env
        self._max_sessions = max(2, int(max_sessions))
        self._idle_ttl_s = max(0.0, float(idle_ttl_s))
        self._sessions: OrderedDict[str, ReplayService] = OrderedDict()
        self._last_seen: dict[str, float] = {}
        now = time.monotonic()
        self._sessions["default"] = default_replay
        self._last_seen["default"] = now
        self._lock = threading.Lock()

    def _evict_idle_locked(self, now: float) -> int:
        if self._idle_ttl_s <= 0.0:
            return 0
        evicted = 0
        for key in list(self._sessions.keys()):
            if key == "default":
                continue
            last_ts = self._last_seen.get(key, now)
            if (now - last_ts) >= self._idle_ttl_s:
                self._sessions.pop(key, None)
                self._last_seen.pop(key, None)
                evicted += 1
        return evicted

    def evict_idle_sessions(self) -> int:
        """Evict non-default sessions idle beyond `idle_ttl_s` and return evicted count."""
        now = time.monotonic()
        with self._lock:
            return self._evict_idle_locked(now)

    def get_session(self, session_id: str) -> ReplayService:
        """Return isolated ReplayService for `session_id`, cloning read-only source."""
        sid = session_id.strip() or "default"
        now = time.monotonic()
        with self._lock:
            self._evict_idle_locked(now)
            existing = self._sessions.get(sid)
            if existing is not None:
                self._sessions.move_to_end(sid)
                self._last_seen[sid] = now
                return existing

            while len(self._sessions) >= self._max_sessions:
                evicted_one = False
                for evict_key in list(self._sessions.keys()):
                    if evict_key != "default":
                        self._sessions.pop(evict_key, None)
                        self._last_seen.pop(evict_key, None)
                        evicted_one = True
                        break
                if not evicted_one:
                    break

            tmpl_src = self._default_replay._source
            tmpl_faults = self._default_replay._fault_service
            tmpl_recovery = self._default_replay.recovery_service
            tmpl_recon = self._default_replay.reconstruction_service
            sess_faults = tmpl_faults.clone_for_session(sid)
            sess_recovery = tmpl_recovery.clone_for_session(sid)
            sess_recon = tmpl_recon.clone_for_session(sid)
            sess_src: FrameSource | None = None
            if isinstance(tmpl_src, DatasetFrameSource):
                sess_src = tmpl_src.clone_for_session(
                    fault_service=sess_faults,
                    recovery_service=sess_recovery,
                    reconstruction_service=sess_recon,
                )
            elif isinstance(tmpl_src, DevFrameSource):
                sess_src = DevFrameSource(self._tarang_env)

            replay = ReplayService(
                source=sess_src,
                repository=self._default_replay._repository,
                health_provider=self._default_replay._health_provider,
                fault_service=sess_faults,
                recovery_service=sess_recovery,
                reconstruction_service=sess_recon,
                base_interval_s=self._default_replay._base_interval_s,
                session_id=sid,
                seed_on_init=False,
            )
            self._sessions[sid] = replay
            self._last_seen[sid] = now
            return replay

    def session_count(self) -> int:
        """Return number of tracked replay sessions (for cap tests)."""
        with self._lock:
            return len(self._sessions)
