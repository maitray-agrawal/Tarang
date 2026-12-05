"""Fault injection lifecycle and precomputed fault-bank service with per-session state."""

from __future__ import annotations

import gc
import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.security import ALLOWED_FAULT_SEVERITIES
from app.repositories.models import TarangRepository
from app.schemas import FailureType, FaultSpec, Modality

logger = logging.getLogger(__name__)

FaultInjectorFn = Callable[..., dict[str, Any]]

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FAULT_BANK_PATH = BACKEND_DIR / "demo_data" / "fault_bank.parquet"

FAULT_PRESET_MAP: dict[tuple[Modality, FailureType], str] = {
    (Modality.ACOUSTIC, FailureType.NOISE): "noise_acoustic",
    (Modality.VIBRATION, FailureType.DROPOUT): "drop_vibration",
    (Modality.ACOUSTIC, FailureType.DROPOUT): "drop_acoustic",
    (Modality.POWER, FailureType.DROPOUT): "drop_power",
    (Modality.VIBRATION, FailureType.DRIFT): "drift_vibration",
    (Modality.VIBRATION, FailureType.SATURATION): "saturation_vibration",
    (Modality.POWER, FailureType.INTERMITTENT): "intermittent_power",
    (Modality.POWER, FailureType.STALE): "stale_power",
}

MODALITY_PREFIX: dict[Modality, str] = {
    Modality.VIBRATION: "vib",
    Modality.ACOUSTIC: "aco",
    Modality.POWER: "pwr",
}

_BANK_META_COLS = frozenset(
    {
        "preset",
        "modality",
        "fault_type",
        "severity",
        "run_id",
        "window_id",
        "seq",
        "t_start_s",
        "t_end_s",
        "split",
        "label",
        "tool",
        "workpiece",
        "has_vibration",
        "has_acoustic",
        "has_power",
        "has_mtconnect",
        "natural_mtc_gap",
        "injected_missing_ratio",
        "clean_target_reliability",
        "vibration_json",
        "acoustic_json",
        "power_json",
        "mtconnect_json",
    }
)


class UnsupportedFaultPresetError(ValueError):
    """Raised when a requested fault does not match a precomputed fault-bank preset."""


@dataclass(frozen=True)
class FaultBankEntry:
    """Immutable precomputed faulted window slice for a single targeted modality."""

    preset: str
    modality: Modality
    fault_type: FailureType
    severity: float
    window_id: str
    signal: tuple[float, ...]
    features: dict[str, float]
    has_modality: bool
    injected_missing_ratio: float
    clean_target_reliability: float
    sdna_reliability: float
    sdna_failure_type: FailureType
    sdna_features: dict[str, float]


class FaultBankIndex:
    """In-memory index over `fault_bank.parquet` keyed by `(preset, severity, window_id)`."""

    _cache_lock = threading.Lock()
    _cache: dict[Path, FaultBankIndex] = {}

    def __init__(
        self,
        *,
        path: Path,
        entries: dict[tuple[str, float, str], FaultBankEntry],
        runs: frozenset[str],
        presets: frozenset[str],
    ) -> None:
        self.path = path
        self._entries = entries
        self.runs = runs
        self.presets = presets

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(
        self,
        *,
        preset: str,
        severity: float,
        window_id: str,
    ) -> FaultBankEntry | None:
        """Return precomputed fault entry for `(preset, severity, window_id)` if present."""
        return self._entries.get((preset, round(float(severity), 3), window_id))

    @classmethod
    def get_cached(cls, path: Path) -> FaultBankIndex:
        """Load and cache `fault_bank.parquet` once per resolved path."""
        resolved = path.resolve()
        with cls._cache_lock:
            cached = cls._cache.get(resolved)
            if cached is not None:
                return cached
        loaded = cls.from_parquet(resolved)
        with cls._cache_lock:
            cls._cache[resolved] = loaded
        return loaded

    @classmethod
    def from_parquet(cls, path: Path) -> FaultBankIndex:
        """Parse `fault_bank.parquet` reading only needed columns to minimize RSS."""
        import pyarrow.parquet as pq

        all_cols = list(pq.ParquetFile(path).schema_arrow.names)
        feat_cols_by_pref: dict[str, list[str]] = {}
        sdna_cols_by_pref: dict[str, list[str]] = {}
        needed_cols: list[str] = [
            "preset",
            "modality",
            "fault_type",
            "severity",
            "run_id",
            "window_id",
        ]
        for col in (
            "has_vibration",
            "has_acoustic",
            "has_power",
            "injected_missing_ratio",
            "clean_target_reliability",
            "vibration_json",
            "acoustic_json",
            "power_json",
        ):
            if col in all_cols:
                needed_cols.append(col)

        for pref in MODALITY_PREFIX.values():
            feat_cols_by_pref[pref] = [
                col
                for col in all_cols
                if col.startswith(f"{pref}_")
                and col not in _BANK_META_COLS
                and not col.startswith("sdna_")
            ]
            rel_col = f"sdna_{pref}_reliability"
            ft_col = f"sdna_{pref}_failure_type"
            sdna_cols_by_pref[pref] = [
                col
                for col in all_cols
                if col.startswith(f"sdna_{pref}_") and col not in {rel_col, ft_col}
            ]
            needed_cols.extend(feat_cols_by_pref[pref])
            needed_cols.extend(sdna_cols_by_pref[pref])
            for meta_sdna in (rel_col, ft_col):
                if meta_sdna in all_cols:
                    needed_cols.append(meta_sdna)

        dedup_cols = list(dict.fromkeys(needed_cols))
        table = pq.read_table(path, columns=dedup_cols)
        rows = table.to_pylist()
        del table

        entries: dict[tuple[str, float, str], FaultBankEntry] = {}
        runs: set[str] = set()
        presets: set[str] = set()

        for row in rows:
            preset = str(row["preset"])
            mod = Modality(str(row["modality"]))
            f_type = FailureType(str(row["fault_type"]))
            severity = round(float(row["severity"]), 3)
            run_id = str(row["run_id"])
            window_id = str(row["window_id"])
            pref = MODALITY_PREFIX[mod]
            sig_col = f"{mod.value}_json"
            raw_sig = json.loads(str(row[sig_col]))
            sig_tuple = tuple(float(v) for v in raw_sig)

            mod_features = {col: float(row[col]) for col in feat_cols_by_pref[pref]}
            sdna_prefix = f"sdna_{pref}_"
            sdna_features = {
                col[len(sdna_prefix) :]: float(row[col]) for col in sdna_cols_by_pref[pref]
            }
            sdna_rel = float(row.get(f"sdna_{pref}_reliability", 0.0))
            sdna_ft_raw = str(row.get(f"sdna_{pref}_failure_type", FailureType.NONE.value))
            try:
                sdna_ft = FailureType(sdna_ft_raw)
            except ValueError:
                sdna_ft = f_type

            entry = FaultBankEntry(
                preset=preset,
                modality=mod,
                fault_type=f_type,
                severity=severity,
                window_id=window_id,
                signal=sig_tuple,
                features=mod_features,
                has_modality=bool(row.get(f"has_{mod.value}", True)),
                injected_missing_ratio=float(row.get("injected_missing_ratio", 0.0)),
                clean_target_reliability=float(row.get("clean_target_reliability", sdna_rel)),
                sdna_reliability=sdna_rel,
                sdna_failure_type=sdna_ft,
                sdna_features=sdna_features,
            )
            entries[(preset, severity, window_id)] = entry
            runs.add(run_id)
            presets.add(preset)

        del rows
        gc.collect()

        logger.info(
            "Loaded FaultBankIndex (%d entries, %d runs, %d presets) from %s",
            len(entries),
            len(runs),
            len(presets),
            path.name,
        )
        return cls(
            path=path,
            entries=entries,
            runs=frozenset(runs),
            presets=frozenset(presets),
        )


def resolve_fault_bank_path(fault_bank_path: Path | str | None = None) -> Path | None:
    """Resolve `backend/demo_data/fault_bank.parquet` cleanly if present."""
    candidate = Path(fault_bank_path) if fault_bank_path is not None else DEFAULT_FAULT_BANK_PATH
    if candidate.is_file():
        return candidate.resolve()
    return None


def _resolve_default_injector() -> FaultInjectorFn | None:
    """Locate ML raw/window fault injector if available without circular import."""
    for mod_name in ("app.sensor_intelligence.fault_injector", "ml.fault_injector"):
        try:
            mod = __import__(mod_name, fromlist=["inject_fault_into_window"])
            fn = getattr(mod, "inject_fault_into_window", None)
            if callable(fn):
                return fn
        except ImportError:
            continue
    return None


class FaultService:
    """Manages active session faults backed by precomputed `fault_bank.parquet` presets."""

    def __init__(
        self,
        *,
        repository: TarangRepository | None = None,
        session_id: str = "default",
        injector_hook: FaultInjectorFn | None = None,
        fault_bank_path: Path | str | None = None,
        _bank_index: FaultBankIndex | None = None,
    ) -> None:
        self._repository = repository
        self._session_id = session_id
        self._injector_hook = injector_hook
        self._lock = threading.RLock()
        self._faults: dict[str, tuple[str, FaultSpec]] = {}

        if _bank_index is not None:
            self._bank: FaultBankIndex | None = _bank_index
        else:
            resolved = resolve_fault_bank_path(fault_bank_path)
            self._bank = FaultBankIndex.get_cached(resolved) if resolved is not None else None

    @property
    def injector_available(self) -> bool:
        """Return whether a fault bank, custom hook, or raw ML injector is available."""
        return (
            self._bank is not None
            or self._injector_hook is not None
            or _resolve_default_injector() is not None
        )

    @property
    def bank_loaded(self) -> bool:
        """Return whether the precomputed fault bank is loaded."""
        return self._bank is not None

    @property
    def bank_size(self) -> int:
        """Return number of precomputed `(preset, severity, window_id)` entries."""
        return len(self._bank) if self._bank is not None else 0

    def clone_for_session(self, session_id: str) -> FaultService:
        """Create an isolated FaultService sharing repo, hook, and read-only fault bank."""
        return FaultService(
            repository=self._repository,
            session_id=session_id,
            injector_hook=self._injector_hook,
            _bank_index=self._bank,
        )

    def validate_preset(
        self,
        spec: FaultSpec,
        *,
        run_id: str | None = None,
        window_id: str | None = None,
    ) -> str:
        """Verify `(modality, type, severity)` corresponds to a supported bank preset."""
        preset = FAULT_PRESET_MAP.get((spec.modality, spec.type))
        if preset is None:
            supported = ", ".join(sorted(FAULT_PRESET_MAP.values()))
            raise UnsupportedFaultPresetError(
                f"Fault ({spec.modality.value}, {spec.type.value}) is not a precomputed "
                f"preset. Supported presets: {supported}."
            )
        sev = round(float(spec.severity), 3)
        if sev not in ALLOWED_FAULT_SEVERITIES:
            raise UnsupportedFaultPresetError("Preset fault severity must be 0.5 or 1.0.")
        if (
            self._bank is not None
            and window_id is not None
            and run_id in self._bank.runs
            and self._bank.lookup(preset=preset, severity=sev, window_id=window_id) is None
        ):
            raise UnsupportedFaultPresetError(
                f"Precomputed fault entry missing for preset={preset!r}, "
                f"severity={sev}, window_id={window_id!r}."
            )
        return preset

    def register_fault(
        self,
        spec: FaultSpec,
        *,
        run_id: str = "global",
        require_preset: bool = False,
        window_id: str | None = None,
    ) -> str:
        """Register an active FaultSpec for this session and persist scenario metadata."""
        if require_preset:
            self.validate_preset(spec, run_id=run_id, window_id=window_id)
        fault_id = f"flt-{uuid.uuid4().hex[:10]}"
        with self._lock:
            self._faults[fault_id] = (run_id, spec)
        if self._repository is not None:
            self._repository.save_failure_scenario(
                fault_id=fault_id,
                run_id=run_id,
                spec=spec,
                session_id=self._session_id,
            )
        return fault_id

    def peek_fault_modality(self, fault_id: str) -> Modality | None:
        """Return the modality associated with an active fault id before clearing."""
        with self._lock:
            entry = self._faults.get(fault_id)
            return entry[1].modality if entry is not None else None

    def has_active_fault_for_modality(
        self, modality: Modality, *, run_id: str | None = None
    ) -> bool:
        """Return whether any active fault currently targets `modality` (optionally scoped)."""
        with self._lock:
            return any(
                spec.modality == modality and (run_id is None or flt_run in {run_id, "global"})
                for flt_run, spec in self._faults.values()
            )

    def clear_fault(self, fault_id: str) -> bool:
        """Remove a registered fault from active state and mark inactive in repository."""
        with self._lock:
            removed = self._faults.pop(fault_id, None) is not None
        if self._repository is not None:
            repo_removed = self._repository.deactivate_failure_scenario(fault_id)
            return removed or repo_removed
        return removed

    def clear_modality_faults(
        self, modality: Modality, *, run_id: str | None = None
    ) -> list[str]:
        """Clear active faults targeting `modality` when initiating reconnection."""
        with self._lock:
            matching = [
                fid
                for fid, (flt_run, spec) in self._faults.items()
                if spec.modality == modality and (run_id is None or flt_run in {run_id, "global"})
            ]
            for fid in matching:
                self._faults.pop(fid, None)
        if self._repository is not None:
            for fid in matching:
                self._repository.deactivate_failure_scenario(fid)
        return matching

    def active_faults_for_window(
        self,
        *,
        run_id: str,
        t_start_s: float,
        t_end_s: float,
    ) -> dict[Modality, FaultSpec]:
        """Return active faults keyed by modality for the given run and window interval."""
        active: dict[Modality, FaultSpec] = {}
        with self._lock:
            snapshot = list(self._faults.values())
        for flt_run, spec in snapshot:
            if flt_run not in {run_id, "global"}:
                continue
            starts_before_end = spec.start_s <= t_end_s
            ends_after_start = spec.duration_s is None or t_start_s < (
                spec.start_s + spec.duration_s
            )
            if starts_before_end and ends_after_start:
                active[spec.modality] = spec
        return active

    def apply_to_window_payload(
        self,
        *,
        run_id: str,
        window_id: str,
        t_start_s: float,
        t_end_s: float,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply active faults using `fault_bank.parquet`, custom hook, or fallback injector."""
        active = self.active_faults_for_window(
            run_id=run_id,
            t_start_s=t_start_s,
            t_end_s=t_end_s,
        )
        out = {
            **payload,
            "features": dict(payload.get("features") or {}),
            "meta": dict(payload.get("meta") or {}),
        }
        if not active:
            return out

        for mod_key in ("vibration", "acoustic", "power", "mtconnect"):
            if mod_key in out and isinstance(out[mod_key], list):
                out[mod_key] = list(out[mod_key])

        sdna_out: dict[str, Any] = dict(out.get("sdna") or {})
        fallback_injector = _resolve_default_injector()

        for spec in active.values():
            if self._injector_hook is not None:
                out = self._injector_hook(out, spec=spec, run_id=run_id, window_id=window_id)
                continue

            preset = FAULT_PRESET_MAP.get((spec.modality, spec.type))
            entry = (
                self._bank.lookup(preset=preset, severity=spec.severity, window_id=window_id)
                if (preset is not None and self._bank is not None)
                else None
            )
            if entry is not None:
                out[spec.modality.value] = list(entry.signal)
                out["features"].update(entry.features)
                out["meta"][f"has_{spec.modality.value}"] = entry.has_modality
                out["meta"]["is_injected_fault"] = True
                out["meta"]["injected_modality"] = spec.modality.value
                out["meta"]["injected_fault_type"] = spec.type.value
                out["meta"]["injected_missing_ratio"] = entry.injected_missing_ratio
                out["meta"]["clean_target_reliability"] = entry.clean_target_reliability
                sdna_out[spec.modality.value] = {
                    "reliability": entry.sdna_reliability,
                    "failure_type": entry.sdna_failure_type,
                    "features": dict(entry.sdna_features),
                }
            elif fallback_injector is not None:
                out = fallback_injector(out, spec=spec, run_id=run_id, window_id=window_id)
                out["meta"]["injected_fault_type"] = spec.type.value

        if sdna_out:
            out["sdna"] = sdna_out
        return out
