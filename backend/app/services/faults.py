"""Fault injection registry and optional raw-injector hook service."""

from __future__ import annotations

import importlib
import logging
import sys
import uuid
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.repositories.models import TarangRepository
from app.schemas import FailureType, FaultSpec, Modality

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_default_injector() -> Callable[..., Any] | None:
    """Resolve `ml.fault_injector.inject_fault_into_window` dynamically when present."""
    if str(REPO_ROOT) not in sys.path and (REPO_ROOT / "ml").is_dir():
        sys.path.insert(0, str(REPO_ROOT))
    try:
        mod = importlib.import_module("ml.fault_injector")
    except ModuleNotFoundError:
        return None
    fn = getattr(mod, "inject_fault_into_window", None)
    return fn if callable(fn) else None


class FaultService:
    """Tracks per-session FaultSpecs, persists scenarios, and hooks into ml.fault_injector."""

    def __init__(
        self,
        repository: TarangRepository | None = None,
        injector_hook: Callable[..., Any] | None = None,
        *,
        session_id: str = "default",
        max_active_faults: int = 32,
    ) -> None:
        self._repository = repository
        self._injector_hook = injector_hook
        self._session_id = session_id
        self._max_active_faults = max(1, int(max_active_faults))
        self._active: OrderedDict[str, tuple[str, FaultSpec]] = OrderedDict()

    def clone_for_session(self, session_id: str) -> FaultService:
        """Create an isolated FaultService sharing repository & injector hook cleanly."""
        return FaultService(
            repository=self._repository,
            injector_hook=self._injector_hook,
            session_id=session_id,
            max_active_faults=self._max_active_faults,
        )

    @property
    def injector_available(self) -> bool:
        """Return whether an explicit or `ml.fault_injector` hook is available."""
        return self._get_injector() is not None

    def _get_injector(self) -> Callable[..., Any] | None:
        if self._injector_hook is not None:
            return self._injector_hook
        return _resolve_default_injector()

    def register_fault(self, spec: FaultSpec, *, run_id: str = "global") -> str:
        """Register a seeded FaultSpec and persist it when a repository is configured."""
        if len(self._active) >= self._max_active_faults:
            self._active.popitem(last=False)
        fault_id = f"flt-{spec.modality.value}-{spec.type.value}-{uuid.uuid4().hex[:8]}"
        self._active[fault_id] = (run_id, spec)
        if self._repository is not None:
            self._repository.save_failure_scenario(
                fault_id=fault_id,
                run_id=run_id,
                spec=spec,
                session_id=self._session_id,
            )
        logger.info(
            "Registered fault %s: modality=%s type=%s severity=%.2f start=%.2f",
            fault_id,
            spec.modality.value,
            spec.type.value,
            spec.severity,
            spec.start_s,
        )
        return fault_id

    def clear_fault(self, fault_id: str) -> bool:
        """Deactivate a registered fault by ID."""
        existed = fault_id in self._active
        self._active.pop(fault_id, None)
        if self._repository is not None:
            db_existed = self._repository.deactivate_failure_scenario(fault_id)
            existed = existed or db_existed
        return existed

    def clear_all(self) -> None:
        """Reset all in-memory active fault injections."""
        self._active.clear()

    def active_faults_for_window(
        self, *, run_id: str, t_start_s: float, t_end_s: float
    ) -> dict[Modality, FaultSpec]:
        """Return active FaultSpecs overlapping [t_start_s, t_end_s] keyed by Modality."""
        matched: dict[Modality, FaultSpec] = {}
        for _fid, (f_run_id, spec) in self._active.items():
            if f_run_id not in ("global", run_id):
                continue
            if spec.type == FailureType.NONE:
                continue
            end_fault = (
                float("inf") if spec.duration_s is None else (spec.start_s + spec.duration_s)
            )
            if t_end_s >= spec.start_s and t_start_s <= end_fault:
                matched[spec.modality] = spec
        return matched

    def apply_to_window_payload(
        self,
        *,
        run_id: str,
        window_id: str,
        t_start_s: float,
        t_end_s: float,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke raw fault injector hook on a window payload when installed and active."""
        faults = self.active_faults_for_window(
            run_id=run_id, t_start_s=t_start_s, t_end_s=t_end_s
        )
        if not faults:
            return payload
        injector = self._get_injector()
        if injector is None:
            return payload
        updated = dict(payload)
        for spec in faults.values():
            updated = injector(updated, spec=spec, run_id=run_id, window_id=window_id)
        return updated
