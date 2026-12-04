"""Pure-NumPy inference service loading from `MODEL_DIR/current` with clean fallback."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.models.fusion.numpy_runtime import DEFAULT_LABELS, NumpyTarangEnsemble
from app.schemas import (
    Availability,
    MachineState,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
    Source,
    TrustEnvelope,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent

logger = logging.getLogger(__name__)

PHYSICAL_MODALITIES: tuple[Modality, ...] = (
    Modality.VIBRATION,
    Modality.ACOUSTIC,
    Modality.POWER,
)
_VERSION_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "config.json",
    "weights.npz",
    "preprocessing.npz",
    "ood_stats.npz",
)


def _has_bundle_files(directory: Path) -> bool:
    return directory.is_dir() and all(
        (directory / name).is_file() for name in _REQUIRED_BUNDLE_FILES
    )


def _candidate_store_dirs(model_dir: str | Path | None = None) -> list[Path]:
    """Return safe, traversal-free candidate directories for `MODEL_DIR`."""
    candidates: list[Path] = []
    if model_dir is not None and str(model_dir).strip():
        raw_str = str(model_dir).strip()
        raw = Path(raw_str)
        if ".." in raw.parts:
            logger.warning("Rejected path traversal in MODEL_DIR=%r", raw_str)
            return []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.extend([BACKEND_DIR / raw, Path.cwd() / raw, REPO_ROOT / raw])
    else:
        candidates.extend([BACKEND_DIR / "model_store", Path.cwd() / "model_store"])
    return [c.resolve() for c in candidates if c.is_dir()]


def resolve_current_bundle_dir(model_dir: str | Path | None = None) -> Path | None:
    """Resolve `MODEL_DIR/current` directory or `MODEL_DIR/current.txt` target safely."""
    for store in _candidate_store_dirs(model_dir):
        direct = store / "current"
        if _has_bundle_files(direct):
            return direct.resolve()

        pointer = store / "current.txt"
        if pointer.is_file():
            version = pointer.read_text(encoding="utf-8").strip()
            if _VERSION_SLUG_RE.match(version):
                target = (store / version).resolve()
                if target.parent == store and _has_bundle_files(target):
                    return target
    return None


def resolve_experiments_dir(model_dir: str | Path | None = None) -> Path | None:
    """Resolve `MODEL_DIR/experiments` safely if present."""
    for store in _candidate_store_dirs(model_dir):
        exp_dir = store / "experiments"
        if exp_dir.is_dir():
            return exp_dir.resolve()
    return None


@dataclass(frozen=True)
class InferenceResult:
    """Normalized modality weights, calibrated TrustEnvelope, and inference latency."""

    modalities: list[ModalityStatus]
    trust: TrustEnvelope
    latency_ms: float


def _normalize_weights(raw_weights: dict[Modality, float]) -> dict[Modality, float]:
    positive = {m: max(0.0, float(v)) for m, v in raw_weights.items()}
    total = sum(positive.values())
    if total <= 0.0:
        return {m: 0.0 for m in PHYSICAL_MODALITIES}
    rounded = {m: round(positive[m] / total, 6) for m in PHYSICAL_MODALITIES}
    # Preserve exact 1.0 sum across available modalities to avoid 1e-6 rounding drift.
    nonzero = [m for m in PHYSICAL_MODALITIES if rounded[m] > 0.0]
    if nonzero:
        drift = round(1.0 - sum(rounded.values()), 6)
        max_mod = max(nonzero, key=lambda m: rounded[m])
        rounded[max_mod] = round(max(0.0, rounded[max_mod] + drift), 6)
    return rounded


class InferenceService:
    """Stateless per-window pure-NumPy inference with graceful availability fallback."""

    FALLBACK_MODEL_VERSION = "tarang-dataset-availability-only"

    def __init__(
        self,
        *,
        ensemble: NumpyTarangEnsemble | None = None,
        bundle_dir: Path | None = None,
    ) -> None:
        self._ensemble = ensemble
        self.bundle_dir = bundle_dir
        if ensemble is not None:
            raw_ver = str(ensemble.config.get("version", "0.1.0"))
            self.model_version = raw_ver if raw_ver.startswith("tarang-") else f"tarang-{raw_ver}"
            thresholds = ensemble.config.get("thresholds", {})
            self._health_threshold = float(thresholds.get("sensor_health_min", 0.55))
            self._confidence_tau = float(thresholds.get("confidence_tau_for_target_cov", 0.0))
            self._ood_max = float(thresholds.get("mahalanobis_ood_max_for_target_cov", 1e9))
            self._adopted_rules = frozenset(
                str(r) for r in ensemble.config.get("adopted_rules", ["sensor_health"])
            )
            logger.info(
                "InferenceService: loaded NumpyTarangEnsemble (%s) from %s",
                self.model_version,
                str(bundle_dir) if bundle_dir is not None else "in-memory",
            )
        else:
            self.model_version = self.FALLBACK_MODEL_VERSION
            self._health_threshold = 0.55
            self._confidence_tau = 0.0
            self._ood_max = 1e9
            self._adopted_rules = frozenset({"sensor_health"})
            logger.info(
                "InferenceService: no NumPy bundle under MODEL_DIR/current; "
                "using availability-only fallback"
            )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path | None = None) -> InferenceService:
        """Load `NumpyTarangEnsemble` from `MODEL_DIR/current` or return fallback."""
        bundle_dir = resolve_current_bundle_dir(model_dir)
        if bundle_dir is None:
            return cls(ensemble=None, bundle_dir=None)
        try:
            ensemble = NumpyTarangEnsemble.load(bundle_dir)
            return cls(ensemble=ensemble, bundle_dir=bundle_dir)
        except Exception as exc:  # noqa: BLE001 - safe fallback on corrupt/incomplete bundle
            logger.warning(
                "Failed loading NumpyTarangEnsemble from %s (%s); using fallback",
                bundle_dir,
                exc,
            )
            return cls(ensemble=None, bundle_dir=None)

    @property
    def model_loaded(self) -> bool:
        """Return whether a trained NumPy ensemble is actively loaded."""
        return self._ensemble is not None

    def infer_window(
        self,
        *,
        features: dict[str, float],
        modalities: list[ModalityStatus],
        recovery_multipliers: dict[Modality, float] | None = None,
        source: Source = Source.REPLAY,
        data_origin: Source = Source.REPLAY,
    ) -> InferenceResult:
        """Run reliability-conditioned fusion and trust/abstention evaluation on one window."""
        t0 = time.perf_counter()
        mults = recovery_multipliers or {}
        by_mod = {m.modality: m for m in modalities}

        avail_mask = np.zeros((1, len(PHYSICAL_MODALITIES)), dtype=np.float64)
        rel_vec = np.zeros((1, len(PHYSICAL_MODALITIES)), dtype=np.float64)

        for idx, mod in enumerate(PHYSICAL_MODALITIES):
            st = by_mod.get(mod)
            if st is None:
                continue
            mult = float(mults.get(mod, 1.0))
            in_gate = st.recovery_phase not in {RecoveryPhase.FAILED, RecoveryPhase.PROBATION}
            is_avail = (st.availability != Availability.MISSING) and (mult > 0.0) and in_gate
            if is_avail:
                avail_mask[0, idx] = 1.0
                rel_vec[0, idx] = float(np.clip(st.reliability * mult, 0.0, 1.0))

        if self._ensemble is not None:
            trust, norm_weights = self._infer_with_ensemble(
                features=features,
                avail_mask=avail_mask,
                rel_vec=rel_vec,
                modalities=modalities,
                data_origin=data_origin,
            )
        else:
            trust, norm_weights = self._infer_availability_fallback(
                avail_mask=avail_mask,
                rel_vec=rel_vec,
                modalities=modalities,
                data_origin=data_origin if source == Source.REPLAY else source,
            )

        updated_modalities: list[ModalityStatus] = []
        for st in modalities:
            w = norm_weights.get(st.modality, 0.0) if st.modality in norm_weights else 0.0
            updated_modalities.append(st.model_copy(update={"weight": w}))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return InferenceResult(
            modalities=updated_modalities,
            trust=trust,
            latency_ms=latency_ms,
        )

    def _infer_with_ensemble(
        self,
        *,
        features: dict[str, float],
        avail_mask: np.ndarray,
        rel_vec: np.ndarray,
        modalities: list[ModalityStatus],
        data_origin: Source,
    ) -> tuple[TrustEnvelope, dict[Modality, float]]:
        assert self._ensemble is not None
        x_by_mod = self._ensemble.preprocessor.transform_feature_rows([features])
        out = self._ensemble.predict_tensors(x_by_mod, rel_vec, avail_mask)

        raw_w_arr = out["weights"][0]
        raw_weights = {
            mod: float(raw_w_arr[idx]) if avail_mask[0, idx] > 0.5 else 0.0
            for idx, mod in enumerate(PHYSICAL_MODALITIES)
        }
        norm_weights = _normalize_weights(raw_weights)

        probs_arr = np.asarray(out["probs"][0], dtype=np.float64)
        probs_arr = np.clip(probs_arr, 0.0, 1.0)
        p_sum = float(np.sum(probs_arr))
        if p_sum > 0.0:
            probs_arr = probs_arr / p_sum
        else:
            probs_arr = np.full(len(DEFAULT_LABELS), 1.0 / len(DEFAULT_LABELS), dtype=np.float64)

        probs_map = {
            MachineState(label): round(float(probs_arr[i]), 6)
            for i, label in enumerate(DEFAULT_LABELS)
        }
        pred_state = MachineState(DEFAULT_LABELS[int(np.argmax(probs_arr))])
        confidence = round(float(np.clip(out["confidence"][0], 0.0, 1.0)), 6)
        uncertainty = round(float(np.clip(out["uncertainty"][0], 0.0, 1.0)), 6)
        ood_dist = float(out["ood_distance"][0])

        healthy_avail = int(
            np.sum((avail_mask[0] > 0.5) & (rel_vec[0] >= self._health_threshold))
        )
        reasons: list[str] = []
        if healthy_avail < 2:
            reasons.append(
                f"failed sensor ({healthy_avail}/3 healthy physical modalities; min 2 required)"
            )
        elif bool(out["abstain"][0]):
            reasons.append("failed sensor (invalid or non-finite physical features)")

        if "confidence" in self._adopted_rules and confidence < self._confidence_tau:
            reasons.append(f"low confidence ({confidence:.3f} < {self._confidence_tau:.3f})")

        if "mahalanobis_ood" in self._adopted_rules and ood_dist > self._ood_max:
            reasons.append(
                f"out of distribution (Mahalanobis {ood_dist:.2f} > {self._ood_max:.2f})"
            )

        observed_cnt, inferred_cnt = self._evidence_counts(modalities)
        trust = TrustEnvelope(
            state=pred_state,
            probs=probs_map,
            confidence=confidence,
            uncertainty=uncertainty,
            abstained=len(reasons) > 0,
            abstain_reason="; ".join(reasons) if reasons else None,
            observed_count=observed_cnt,
            inferred_count=inferred_cnt,
            model_version=self.model_version,
            data_origin=data_origin,
        )
        return trust, norm_weights

    def _infer_availability_fallback(
        self,
        *,
        avail_mask: np.ndarray,
        rel_vec: np.ndarray,
        modalities: list[ModalityStatus],
        data_origin: Source,
    ) -> tuple[TrustEnvelope, dict[Modality, float]]:
        raw_weights = {
            mod: float(rel_vec[0, idx]) if avail_mask[0, idx] > 0.5 else 0.0
            for idx, mod in enumerate(PHYSICAL_MODALITIES)
        }
        norm_weights = _normalize_weights(raw_weights)
        observed_cnt, inferred_cnt = self._evidence_counts(modalities)
        uniform_prob = round(1.0 / 3.0, 4)
        trust = TrustEnvelope(
            state=(
                MachineState.NORMAL
                if observed_cnt == len(PHYSICAL_MODALITIES)
                else MachineState.ABNORMAL
            ),
            probs={
                MachineState.NORMAL: uniform_prob,
                MachineState.ABNORMAL: uniform_prob,
                MachineState.DEFECTIVE_TOOL: round(1.0 - 2.0 * uniform_prob, 4),
            },
            confidence=round(1.0 - 2.0 * uniform_prob, 4),
            uncertainty=1.0,
            abstained=True,
            abstain_reason="Availability-only dataset replay (no fusion model loaded yet)",
            observed_count=observed_cnt,
            inferred_count=inferred_cnt,
            model_version=self.FALLBACK_MODEL_VERSION,
            data_origin=data_origin,
        )
        return trust, norm_weights

    @staticmethod
    def _evidence_counts(modalities: list[ModalityStatus]) -> tuple[int, int]:
        phys = [m for m in modalities if m.modality != Modality.MTCONNECT]
        observed_cnt = sum(1 for m in phys if m.availability != Availability.MISSING)
        inferred_cnt = sum(1 for m in phys if m.provenance == Provenance.INFERRED)
        return observed_cnt, inferred_cnt
