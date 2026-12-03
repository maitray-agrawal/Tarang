from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from app.core.db import Base, session_scope
from app.schemas import (
    Availability,
    EventKind,
    EventLevel,
    FailureType,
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


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MachineORM(Base):
    """Monitored CNC machine configuration table."""

    __tablename__ = "machines"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    spindle_rpm: Mapped[float] = mapped_column(Float, nullable=False)
    feed_mm_min: Mapped[float] = mapped_column(Float, nullable=False)
    tool: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RunORM(Base):
    """Replayable machining run metadata table."""

    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    machine_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("machines.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(String(256), nullable=False)
    split: Mapped[str] = mapped_column(String(32), default="test", nullable=False)
    data_origin: Mapped[str] = mapped_column(String(32), default="replay", nullable=False)
    synthetic_dev: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    window_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SignalWindowORM(Base):
    """Synchronized signal window metadata (no large raw array payloads)."""

    __tablename__ = "signal_windows"

    window_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="replay", nullable=False)
    data_origin: Mapped[str] = mapped_column(String(32), default="replay", nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    spindle_rpm: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    feed_mm_min: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class PredictionORM(Base):
    """Calibrated classification prediction and TrustEnvelope summary."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), default="default", nullable=False, index=True
    )
    window_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("signal_windows.window_id", ondelete="CASCADE"), nullable=False
    )
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    probs_json: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty: Mapped[float] = mapped_column(Float, nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    abstain_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    observed_count: Mapped[int] = mapped_column(Integer, nullable=False)
    inferred_count: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    data_origin: Mapped[str] = mapped_column(String(32), default="replay", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EvidenceItemORM(Base):
    """Per-modality reliability, provenance, and fusion weight record."""

    __tablename__ = "evidence_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    window_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("signal_windows.window_id", ondelete="CASCADE"), nullable=False
    )
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    availability: Mapped[str] = mapped_column(String(32), nullable=False)
    reliability: Mapped[float] = mapped_column(Float, nullable=False)
    failure_type: Mapped[str] = mapped_column(String(32), nullable=False)
    recovery_phase: Mapped[str] = mapped_column(String(32), nullable=False)
    provenance: Mapped[str] = mapped_column(String(32), nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False)


class SystemEventORM(Base):
    """Audit log of failure, recovery, abstention, and system events."""

    __tablename__ = "system_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), default="default", nullable=False, index=True
    )
    run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    window_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    level: Mapped[str] = mapped_column(String(16), nullable=False)
    modality: Mapped[str | None] = mapped_column(String(32), nullable=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)


class FailureScenarioORM(Base):
    """Registered seeded fault injection specifications."""

    __tablename__ = "failure_scenarios"

    fault_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), default="default", nullable=False, index=True
    )
    run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    fault_type: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[float] = mapped_column(Float, nullable=False)
    start_s: Mapped[float] = mapped_column(Float, nullable=False)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ExperimentRunORM(Base):
    """Stored E1-E7 benchmark artifact metadata and serialized results."""

    __tablename__ = "experiment_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    seeds: Mapped[int] = mapped_column(Integer, nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelVersionORM(Base):
    """Registered encoder, fusion, and Ghost Channel model versions."""

    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(128), primary_key=True)
    description: Mapped[str] = mapped_column(String(256), nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TarangRepository:
    """Typed repository encapsulating all SQLAlchemy 2 parameterized read/write operations."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        max_rows_per_session: int = 250,
    ) -> None:
        self._session_factory = session_factory
        self._max_rows_per_session = max(10, int(max_rows_per_session))

    def seed_dev_defaults(
        self,
        machine: MachineInfo,
        run_id: str,
        run_label: str,
        model_version: str,
    ) -> None:
        """Seed initial dev/test machine, run, and model metadata idempotently."""
        with session_scope(self._session_factory) as session:
            if session.get(MachineORM, machine.id) is None:
                session.add(
                    MachineORM(
                        id=machine.id,
                        spindle_rpm=machine.spindle_rpm,
                        feed_mm_min=machine.feed_mm_min,
                        tool=machine.tool,
                    )
                )
            if session.get(RunORM, run_id) is None:
                session.add(
                    RunORM(
                        run_id=run_id,
                        machine_id=machine.id,
                        label=run_label,
                        split="test",
                        data_origin=Source.REPLAY.value,
                        synthetic_dev=True,
                        duration_s=180.0,
                        window_count=120,
                    )
                )
            if session.get(ModelVersionORM, model_version) is None:
                session.add(
                    ModelVersionORM(
                        version=model_version,
                        description="Day-1 synthetic_dev stub (no trained weights loaded)",
                        artifact_path="",
                        is_active=True,
                    )
                )

    def seed_dataset_runs(
        self,
        *,
        machine: MachineInfo,
        runs: list[dict[str, Any]],
        model_version: str,
    ) -> None:
        """Persist real dataset machine and DEV run catalog entries idempotently."""
        with session_scope(self._session_factory) as session:
            if session.get(MachineORM, machine.id) is None:
                session.add(
                    MachineORM(
                        id=machine.id,
                        spindle_rpm=machine.spindle_rpm,
                        feed_mm_min=machine.feed_mm_min,
                        tool=machine.tool,
                    )
                )
            for run in runs:
                rid = str(run["run_id"])
                existing = session.get(RunORM, rid)
                if existing is None:
                    session.add(
                        RunORM(
                            run_id=rid,
                            machine_id=machine.id,
                            label=str(run["label"]),
                            split=str(run.get("split", "val")),
                            data_origin=Source.REPLAY.value,
                            synthetic_dev=False,
                            duration_s=float(run.get("duration_s", 0.0)),
                            window_count=int(run.get("window_count", 0)),
                        )
                    )
            if session.get(ModelVersionORM, model_version) is None:
                session.add(
                    ModelVersionORM(
                        version=model_version,
                        description="Dataset replay (availability-only until fusion loaded)",
                        artifact_path="",
                        is_active=True,
                    )
                )

    def save_failure_scenario(
        self,
        *,
        fault_id: str,
        run_id: str,
        spec: Any,
        session_id: str = "default",
    ) -> None:
        """Persist a registered FaultSpec scenario with bounded per-session growth."""
        with session_scope(self._session_factory) as session:
            if session.get(FailureScenarioORM, fault_id) is None:
                session.add(
                    FailureScenarioORM(
                        fault_id=fault_id,
                        session_id=session_id,
                        run_id=run_id,
                        modality=spec.modality.value,
                        fault_type=spec.type.value,
                        severity=float(spec.severity),
                        start_s=float(spec.start_s),
                        duration_s=float(spec.duration_s) if spec.duration_s is not None else None,
                        seed=int(spec.seed),
                        active=True,
                    )
                )
                session.flush()
            self._prune_session_failures(session, session_id)

    def _prune_session_failures(self, session: Session, session_id: str) -> None:
        """Keep at most `max_rows_per_session` failure rows per session."""
        rows = (
            session.query(FailureScenarioORM)
            .filter(FailureScenarioORM.session_id == session_id)
            .order_by(FailureScenarioORM.created_at.desc())
            .all()
        )
        if len(rows) > self._max_rows_per_session:
            for stale in rows[self._max_rows_per_session :]:
                session.delete(stale)

    def _prune_session_streams(self, session: Session, session_id: str) -> None:
        """Bound PredictionORM & SystemEventORM rows per session (SQLAlchemy ORM only)."""
        pred_ids = [
            row_id
            for (row_id,) in session.query(PredictionORM.id)
            .filter(PredictionORM.session_id == session_id)
            .order_by(PredictionORM.id.desc())
            .offset(self._max_rows_per_session)
            .all()
        ]
        if pred_ids:
            session.query(PredictionORM).filter(PredictionORM.id.in_(pred_ids)).delete(
                synchronize_session=False
            )

        ev_ids = [
            row_id
            for (row_id,) in session.query(SystemEventORM.id)
            .filter(SystemEventORM.session_id == session_id)
            .order_by(SystemEventORM.id.desc())
            .offset(self._max_rows_per_session)
            .all()
        ]
        if ev_ids:
            session.query(SystemEventORM).filter(SystemEventORM.id.in_(ev_ids)).delete(
                synchronize_session=False
            )

        # Bound total EvidenceItemORM / SignalWindowORM across long-running containers
        max_windows = max(self._max_rows_per_session, 1000)
        old_wids = [
            wid
            for (wid,) in session.query(SignalWindowORM.window_id)
            .order_by(SignalWindowORM.ts.desc(), SignalWindowORM.seq.desc())
            .offset(max_windows)
            .all()
        ]
        if old_wids:
            session.query(EvidenceItemORM).filter(
                EvidenceItemORM.window_id.in_(old_wids)
            ).delete(synchronize_session=False)
            session.query(PredictionORM).filter(
                PredictionORM.window_id.in_(old_wids)
            ).delete(synchronize_session=False)
            session.query(SignalWindowORM).filter(
                SignalWindowORM.window_id.in_(old_wids)
            ).delete(synchronize_session=False)

    def deactivate_failure_scenario(self, fault_id: str) -> bool:
        """Mark a FailureScenarioORM inactive and return whether it existed."""
        with session_scope(self._session_factory) as session:
            row = session.get(FailureScenarioORM, fault_id)
            if row is None:
                return False
            row.active = False
            return True

    def list_machines(self) -> list[MachineInfo]:
        """Return all registered machines ordered by id."""
        with session_scope(self._session_factory) as session:
            rows = session.query(MachineORM).order_by(MachineORM.id.asc()).all()
            return [
                MachineInfo(
                    id=row.id,
                    spindle_rpm=row.spindle_rpm,
                    feed_mm_min=row.feed_mm_min,
                    tool=row.tool,
                )
                for row in rows
            ]

    def list_runs(self) -> list[dict[str, Any]]:
        """Return replayable runs with explicit synthetic_dev provenance markers."""
        with session_scope(self._session_factory) as session:
            rows = session.query(RunORM).order_by(RunORM.run_id.asc()).all()
            return [
                {
                    "run_id": row.run_id,
                    "machine_id": row.machine_id,
                    "label": row.label,
                    "split": row.split,
                    "data_origin": row.data_origin,
                    "synthetic_dev": row.synthetic_dev,
                    "duration_s": row.duration_s,
                    "window_count": row.window_count,
                }
                for row in rows
            ]

    def record_frame(self, frame: StreamFrame, *, session_id: str = "default") -> None:
        """Persist bounded signal window metadata, prediction, evidence, and events."""
        with session_scope(self._session_factory) as session:
            if session.get(MachineORM, frame.machine.id) is None:
                session.add(
                    MachineORM(
                        id=frame.machine.id,
                        spindle_rpm=frame.machine.spindle_rpm,
                        feed_mm_min=frame.machine.feed_mm_min,
                        tool=frame.machine.tool,
                    )
                )
            if session.get(RunORM, frame.run_id) is None:
                session.add(
                    RunORM(
                        run_id=frame.run_id,
                        machine_id=frame.machine.id,
                        label=frame.run_id,
                        split="test",
                        data_origin=frame.data_origin.value,
                        synthetic_dev="synthetic_dev" in frame.run_id,
                        duration_s=180.0,
                        window_count=120,
                    )
                )

            existing_win = session.get(SignalWindowORM, frame.window_id)
            if existing_win is None:
                session.add(
                    SignalWindowORM(
                        window_id=frame.window_id,
                        run_id=frame.run_id,
                        seq=frame.seq,
                        ts=frame.ts,
                        source=frame.source.value,
                        data_origin=frame.data_origin.value,
                        is_synthetic="synthetic_dev" in frame.run_id,
                        spindle_rpm=frame.machine.spindle_rpm,
                        feed_mm_min=frame.machine.feed_mm_min,
                    )
                )
                for item in frame.modalities:
                    session.add(
                        EvidenceItemORM(
                            window_id=frame.window_id,
                            modality=item.modality.value,
                            availability=item.availability.value,
                            reliability=item.reliability,
                            failure_type=item.failure_type.value,
                            recovery_phase=item.recovery_phase.value,
                            provenance=item.provenance.value,
                            weight=item.weight,
                        )
                    )
            session.add(
                PredictionORM(
                    session_id=session_id,
                    window_id=frame.window_id,
                    state=frame.trust.state.value,
                    probs_json=json.dumps({k.value: v for k, v in frame.trust.probs.items()}),
                    confidence=frame.trust.confidence,
                    uncertainty=frame.trust.uncertainty,
                    abstained=frame.trust.abstained,
                    abstain_reason=frame.trust.abstain_reason,
                    observed_count=frame.trust.observed_count,
                    inferred_count=frame.trust.inferred_count,
                    model_version=frame.trust.model_version,
                    data_origin=frame.trust.data_origin.value,
                )
            )
            for ev in frame.events:
                session.add(
                    SystemEventORM(
                        session_id=session_id,
                        run_id=frame.run_id,
                        window_id=frame.window_id,
                        ts=ev.ts,
                        level=ev.level.value,
                        modality=ev.modality.value if ev.modality else None,
                        message=ev.message,
                        kind=ev.kind.value,
                    )
                )
            session.flush()
            self._prune_session_streams(session, session_id)

    def get_latest_trust(self, *, session_id: str | None = None) -> TrustEnvelope | None:
        """Return the most recently recorded TrustEnvelope from persistence."""
        with session_scope(self._session_factory) as session:
            q = session.query(PredictionORM)
            if session_id is not None:
                q = q.filter(PredictionORM.session_id == session_id)
            row = q.order_by(PredictionORM.id.desc()).first()
            if row is None:
                return None
            raw_probs: dict[str, float] = json.loads(row.probs_json)
            probs = {MachineState(k): float(v) for k, v in raw_probs.items()}
            return TrustEnvelope(
                state=MachineState(row.state),
                probs=probs,
                confidence=row.confidence,
                uncertainty=row.uncertainty,
                abstained=row.abstained,
                abstain_reason=row.abstain_reason,
                observed_count=row.observed_count,
                inferred_count=row.inferred_count,
                model_version=row.model_version,
                data_origin=Source(row.data_origin),
            )

    def get_latest_modalities(self) -> list[ModalityStatus]:
        """Return ModalityStatus rows for the most recently recorded window."""
        with session_scope(self._session_factory) as session:
            latest = session.query(PredictionORM).order_by(PredictionORM.id.desc()).first()
            if latest is None:
                return []
            items = (
                session.query(EvidenceItemORM)
                .filter(EvidenceItemORM.window_id == latest.window_id)
                .order_by(EvidenceItemORM.id.asc())
                .all()
            )
            return [
                ModalityStatus(
                    modality=Modality(row.modality),
                    availability=Availability(row.availability),
                    reliability=row.reliability,
                    failure_type=FailureType(row.failure_type),
                    recovery_phase=RecoveryPhase(row.recovery_phase),
                    provenance=Provenance(row.provenance),
                    weight=row.weight,
                )
                for row in items
            ]

    def list_events(self, limit: int = 50, *, session_id: str | None = None) -> list[SystemEvent]:
        """Return recent system events ordered newest-first."""
        with session_scope(self._session_factory) as session:
            q = session.query(SystemEventORM)
            if session_id is not None:
                q = q.filter(SystemEventORM.session_id == session_id)
            rows = q.order_by(SystemEventORM.id.desc()).limit(limit).all()
            return [
                SystemEvent(
                    ts=row.ts,
                    level=EventLevel(row.level),
                    modality=Modality(row.modality) if row.modality else None,
                    message=row.message,
                    kind=EventKind(row.kind),
                )
                for row in rows
            ]
