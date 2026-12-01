"""Signal DNA sensor-health scoring and failure-type diagnosis."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from app.schemas import (
    Availability,
    FailureType,
    FaultSpec,
    Modality,
    ModalityStatus,
    Provenance,
    RecoveryPhase,
)
from app.services.health import (
    PHYSICAL_MODALITIES,
    AvailabilityOnlyHealthProvider,
    HealthProvider,
)

logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent

SIGNAL_DNA_CLASSES: tuple[str, ...] = (
    FailureType.NONE.value,
    FailureType.DROPOUT.value,
    FailureType.INTERMITTENT.value,
    FailureType.NOISE.value,
    FailureType.DRIFT.value,
    FailureType.SATURATION.value,
    FailureType.FLATLINE.value,
    FailureType.STALE.value,
)

SIGNAL_DNA_FEATURE_NAMES: tuple[str, ...] = (
    "missing_ratio",
    "flatline_variance",
    "log_variance",
    "diff_zero_ratio",
    "max_stale_run_ratio",
    "unique_ratio",
    "clip_ratio",
    "noise_floor_shift",
    "drift_mean_z",
    "drift_slope_z",
    "ks_stat",
    "natural_gap_flag",
)


@dataclass(frozen=True)
class ModalityReferenceStats:
    """Healthy TRAIN-only distributional statistics used for drift/noise/clipping comparison."""

    mean: float
    std: float
    diff_std: float
    p99_abs: float
    quantiles_101: list[float]

    @classmethod
    def fit_from_arrays(cls, arrays: list[np.ndarray]) -> ModalityReferenceStats:
        """Fit healthy baseline stats strictly from clean TRAIN arrays."""
        vals = []
        diffs = []
        for arr in arrays:
            a = np.asarray(arr, dtype=np.float64)
            a = a[np.isfinite(a)]
            if a.size == 0:
                continue
            vals.append(a)
            if a.size >= 2:
                diffs.append(np.diff(a))
        if not vals:
            q = np.zeros(101, dtype=np.float64)
            return cls(mean=0.0, std=1.0, diff_std=1.0, p99_abs=1.0, quantiles_101=q.tolist())

        all_v = np.concatenate(vals)
        all_d = np.concatenate(diffs) if diffs else np.array([0.0], dtype=np.float64)
        q = np.quantile(all_v, np.linspace(0.0, 1.0, 101))
        return cls(
            mean=float(np.mean(all_v)),
            std=max(1e-6, float(np.std(all_v))),
            diff_std=max(1e-6, float(np.std(all_d))),
            p99_abs=max(1e-6, float(np.percentile(np.abs(all_v), 99))),
            quantiles_101=[float(x) for x in q],
        )


def _max_constant_run_ratio(arr: np.ndarray) -> float:
    if arr.size <= 1:
        return 1.0 if arr.size == 1 else 0.0
    same = np.abs(np.diff(arr)) <= 1e-12
    best = 1
    cur = 1
    for flag in same:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return float(best / arr.size)


def _approx_ks_against_quantiles(sample: np.ndarray, ref_q: np.ndarray) -> float:
    if sample.size == 0 or ref_q.size == 0:
        return 1.0
    s_sorted = np.sort(sample)
    # Compare empirical CDF at the 101 reference quantiles
    emp_cdf = np.searchsorted(s_sorted, ref_q, side="right") / float(s_sorted.size)
    ref_cdf = np.linspace(0.0, 1.0, len(ref_q))
    return float(np.max(np.abs(emp_cdf - ref_cdf)))


def extract_signal_dna_features(
    signal: np.ndarray | None,
    *,
    ref_stats: ModalityReferenceStats | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute interpretable physical health descriptors for one modality window."""
    m = meta or {}
    natural_gap = bool(m.get("natural_mtc_gap", False))
    explicit_missing = float(m.get("injected_missing_ratio", 0.0))

    if signal is None or np.asarray(signal).size == 0:
        # Empty array with natural gap flag only means MTConnect polled 0 times naturally
        is_drop = 0.0 if (natural_gap and not m.get("is_injected_fault", False)) else 1.0
        return {
            "missing_ratio": max(explicit_missing, is_drop),
            "flatline_variance": 0.0,
            "log_variance": -12.0,
            "diff_zero_ratio": 1.0 if is_drop else 0.0,
            "max_stale_run_ratio": 1.0 if is_drop else 0.0,
            "unique_ratio": 0.0,
            "clip_ratio": 0.0,
            "noise_floor_shift": -5.0 if is_drop else 0.0,
            "drift_mean_z": 0.0,
            "drift_slope_z": 0.0,
            "ks_stat": 1.0 if is_drop else 0.0,
            "natural_gap_flag": 1.0 if natural_gap else 0.0,
        }

    arr = np.asarray(signal, dtype=np.float64).ravel()
    n = arr.size
    finite_mask = np.isfinite(arr)
    nan_frac = float(1.0 - np.mean(finite_mask))
    valid = arr[finite_mask]

    if valid.size == 0:
        return {
            "missing_ratio": 1.0,
            "flatline_variance": 0.0,
            "log_variance": -12.0,
            "diff_zero_ratio": 1.0,
            "max_stale_run_ratio": 1.0,
            "unique_ratio": 0.0,
            "clip_ratio": 0.0,
            "noise_floor_shift": -5.0,
            "drift_mean_z": 0.0,
            "drift_slope_z": 0.0,
            "ks_stat": 1.0,
            "natural_gap_flag": 1.0 if natural_gap else 0.0,
        }

    # Note: zero-masked burst dropouts (not natural hold) show up in explicit_missing / exact 0s
    exact_zero_frac = float(np.mean(valid == 0.0))
    miss_est = max(explicit_missing, nan_frac)
    if exact_zero_frac > 0.99:
        miss_est = max(miss_est, 1.0)
    elif exact_zero_frac >= 0.12 and not natural_gap and np.std(valid) > 0:
        # Heuristic zero-burst check for intermittent dropouts (not carried-forward gaps)
        miss_est = max(miss_est, exact_zero_frac)

    var = float(np.var(valid))
    log_var = float(np.log10(max(var, 1e-12)))
    if valid.size >= 2:
        diffs = np.diff(valid)
        diff_zero_ratio = float(np.mean(np.abs(diffs) <= 1e-12))
        diff_std = float(np.std(diffs))
    else:
        diff_zero_ratio = 1.0
        diff_std = 0.0

    stale_run_ratio = _max_constant_run_ratio(valid)
    unique_ratio = float(len(np.unique(np.round(valid, 8))) / max(1, valid.size))

    max_abs = float(np.max(np.abs(valid)))
    if max_abs > 1e-6:
        near_rail = np.abs(np.abs(valid) - max_abs) <= (1e-3 * max_abs)
        clip_ratio = float(np.mean(near_rail))
        # Distinguish a single clean sine peak from true clipping (>= 3% pinned at rail)
        if int(np.sum(near_rail)) <= 2 and n >= 16:
            clip_ratio = 0.0
    else:
        clip_ratio = 0.0

    ref_mean = ref_stats.mean if ref_stats else float(np.mean(valid))
    ref_std = ref_stats.std if ref_stats else max(1e-6, float(np.std(valid)))
    ref_diff = ref_stats.diff_std if ref_stats else max(1e-6, diff_std)
    ref_q = (
        np.asarray(ref_stats.quantiles_101, dtype=np.float64)
        if ref_stats
        else np.quantile(valid, np.linspace(0.0, 1.0, 101))
    )

    noise_shift = float(np.log10(max(diff_std, 1e-9) / max(ref_diff, 1e-9)))
    drift_mean_z = float(abs(float(np.mean(valid)) - ref_mean) / max(ref_std, 1e-6))

    if valid.size >= 3:
        x = np.linspace(-0.5, 0.5, valid.size, dtype=np.float64)
        slope = float(np.dot(x, valid - float(np.mean(valid))) / max(1e-12, float(np.dot(x, x))))
        drift_slope_z = float(abs(slope) / max(ref_std, 1e-6))
    else:
        drift_slope_z = 0.0

    ks = _approx_ks_against_quantiles(valid, ref_q)

    return {
        "missing_ratio": float(np.clip(miss_est, 0.0, 1.0)),
        "flatline_variance": var,
        "log_variance": log_var,
        "diff_zero_ratio": float(np.clip(diff_zero_ratio, 0.0, 1.0)),
        "max_stale_run_ratio": float(np.clip(stale_run_ratio, 0.0, 1.0)),
        "unique_ratio": float(np.clip(unique_ratio, 0.0, 1.0)),
        "clip_ratio": float(np.clip(clip_ratio, 0.0, 1.0)),
        "noise_floor_shift": noise_shift,
        "drift_mean_z": drift_mean_z,
        "drift_slope_z": drift_slope_z,
        "ks_stat": float(np.clip(ks, 0.0, 1.0)),
        "natural_gap_flag": 1.0 if natural_gap else 0.0,
    }


def _vectorize_dna_features(feats: dict[str, float]) -> np.ndarray:
    return np.array([float(feats[k]) for k in SIGNAL_DNA_FEATURE_NAMES], dtype=np.float64)


class SignalDNAModel:
    """Trained failure classifier + calibrated reliability [0, 1] estimator per sensor stream."""

    def __init__(
        self,
        *,
        ref_stats_by_mod: dict[str, ModalityReferenceStats],
        clf: HistGradientBoostingClassifier,
        reg: HistGradientBoostingRegressor,
        seed: int = 42,
    ) -> None:
        self.ref_stats_by_mod = ref_stats_by_mod
        self.clf = clf
        self.reg = reg
        self.seed = seed

    @classmethod
    def fit(
        cls,
        *,
        X: np.ndarray,
        y_fault_type: list[str],
        y_reliability: np.ndarray,
        ref_stats_by_mod: dict[str, ModalityReferenceStats],
        seed: int = 42,
    ) -> SignalDNAModel:
        """Fit Signal DNA classifier & reliability regressor strictly on TRAIN examples."""
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X, np.asarray(y_fault_type, dtype=object))

        reg = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=10,
            random_state=seed,
        )
        reg.fit(X, np.clip(np.asarray(y_reliability, dtype=np.float64), 0.0, 1.0))
        return cls(ref_stats_by_mod=ref_stats_by_mod, clf=clf, reg=reg, seed=seed)

    def predict_one(
        self,
        modality: str,
        signal: np.ndarray | None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Predict failure type, probabilities, and calibrated reliability in [0, 1]."""
        m = meta or {}
        # Guard natural MTConnect gaps cleanly: natural polling pauses are NEVER faults.
        if (
            modality == Modality.POWER.value
            and m.get("natural_mtc_gap", False)
            and not m.get("is_injected_fault", False)
            and float(m.get("injected_missing_ratio", 0.0)) == 0.0
        ):
            if signal is None or np.asarray(signal).size == 0 or np.all(np.isfinite(signal)):
                feats = extract_signal_dna_features(
                    signal, ref_stats=self.ref_stats_by_mod.get(modality), meta=m
                )
                return {
                    "failure_type": FailureType.NONE.value,
                    "reliability": 0.92,
                    "natural_gap_protected": True,
                    "features": feats,
                }

        ref = self.ref_stats_by_mod.get(modality)
        feats = extract_signal_dna_features(signal, ref_stats=ref, meta=m)
        vec = _vectorize_dna_features(feats).reshape(1, -1)

        probs = self.clf.predict_proba(vec)[0]
        cls_list = [str(c) for c in self.clf.classes_]
        pred_type = cls_list[int(np.argmax(probs))]
        p_none = float(probs[cls_list.index(FailureType.NONE.value)]) if (
            FailureType.NONE.value in cls_list
        ) else 0.5

        reg_rel = float(np.clip(self.reg.predict(vec)[0], 0.0, 1.0))
        reliability = round(float(np.clip(0.5 * reg_rel + 0.5 * p_none, 0.0, 1.0)), 4)
        if pred_type == FailureType.DROPOUT.value or feats["missing_ratio"] >= 0.99:
            pred_type = FailureType.DROPOUT.value
            reliability = 0.0

        return {
            "failure_type": pred_type,
            "reliability": reliability,
            "natural_gap_protected": False,
            "features": feats,
        }

    def predict_batch(
        self,
        items: list[tuple[str, np.ndarray | None, dict[str, Any] | None]],
    ) -> list[dict[str, Any]]:
        """Vectorized batch Signal DNA prediction across multiple modalities in one call."""
        results: list[dict[str, Any] | None] = [None] * len(items)
        eval_indices: list[int] = []
        eval_feats: list[dict[str, float]] = []
        eval_vecs: list[np.ndarray] = []

        for idx, (modality, signal, meta) in enumerate(items):
            m = meta or {}
            ref = self.ref_stats_by_mod.get(modality)
            if (
                modality == Modality.POWER.value
                and m.get("natural_mtc_gap", False)
                and not m.get("is_injected_fault", False)
                and float(m.get("injected_missing_ratio", 0.0)) == 0.0
            ):
                if signal is None or np.asarray(signal).size == 0 or np.all(np.isfinite(signal)):
                    feats = extract_signal_dna_features(signal, ref_stats=ref, meta=m)
                    results[idx] = {
                        "failure_type": FailureType.NONE.value,
                        "reliability": 0.92,
                        "natural_gap_protected": True,
                        "features": feats,
                    }
                    continue
            feats = extract_signal_dna_features(signal, ref_stats=ref, meta=m)
            eval_indices.append(idx)
            eval_feats.append(feats)
            eval_vecs.append(_vectorize_dna_features(feats))

        if eval_vecs:
            mat = np.vstack(eval_vecs)
            probs = self.clf.predict_proba(mat)
            reg_rels = np.clip(self.reg.predict(mat), 0.0, 1.0)
            cls_list = [str(c) for c in self.clf.classes_]
            p_none_idx = (
                cls_list.index(FailureType.NONE.value)
                if FailureType.NONE.value in cls_list
                else None
            )
            for row_i, orig_i in enumerate(eval_indices):
                feats = eval_feats[row_i]
                p_row = probs[row_i]
                pred_type = cls_list[int(np.argmax(p_row))]
                p_none = float(p_row[p_none_idx]) if p_none_idx is not None else 0.5
                reliability = round(
                    float(np.clip(0.5 * float(reg_rels[row_i]) + 0.5 * p_none, 0.0, 1.0)), 4
                )
                if pred_type == FailureType.DROPOUT.value or feats["missing_ratio"] >= 0.99:
                    pred_type = FailureType.DROPOUT.value
                    reliability = 0.0
                results[orig_i] = {
                    "failure_type": pred_type,
                    "reliability": reliability,
                    "natural_gap_protected": False,
                    "features": feats,
                }

        return [r for r in results if r is not None]

    def save(self, path: Path) -> None:
        """Persist SignalDNAModel artifact with joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SignalDNAModel:
        """Load persisted SignalDNAModel artifact."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SignalDNAModel in {path}, got {type(obj)}")
        return obj


def resolve_signal_dna_model_path(model_dir: str | Path | None = None) -> Path | None:
    """Resolve `signal_dna.joblib` without relying on gitignored artifacts/ by default."""
    candidates: list[Path] = []
    if model_dir is not None and str(model_dir).strip():
        raw = Path(model_dir)
        if raw.is_absolute():
            candidates.append(raw / "signal_dna.joblib")
        else:
            candidates.extend(
                [
                    BACKEND_DIR / raw / "signal_dna.joblib",
                    Path.cwd() / raw / "signal_dna.joblib",
                    REPO_ROOT / raw / "signal_dna.joblib",
                ]
            )
    else:
        candidates.extend(
            [
                BACKEND_DIR / "model_store" / "signal_dna.joblib",
                Path.cwd() / "model_store" / "signal_dna.joblib",
            ]
        )

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class SignalDNAHealthProvider(HealthProvider):
    """Default HealthProvider backed by a trained SignalDNAModel in model_store/."""

    def __init__(
        self,
        model: SignalDNAModel,
        *,
        model_path: Path | None = None,
    ) -> None:
        self._model = model
        self.model_path = model_path
        self.last_latency_ms: float = 0.0
        logger.info(
            "HealthProvider: using trained SignalDNAHealthProvider (seed=%d, model_path=%s)",
            model.seed,
            str(model_path) if model_path is not None else "in-memory",
        )

    @classmethod
    def from_model_store(cls, model_dir: str | Path | None = None) -> SignalDNAHealthProvider:
        """Load promoted SignalDNAModel from `backend/model_store` (or explicit `model_dir`)."""
        resolved = resolve_signal_dna_model_path(model_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"Signal DNA model not found for model_dir={model_dir!r} "
                f"(default store: {BACKEND_DIR / 'model_store'})"
            )
        return cls(SignalDNAModel.load(resolved), model_path=resolved)

    @staticmethod
    def _modality_meta(
        base_meta: dict[str, Any],
        mod: Modality,
        fault: FaultSpec | None,
    ) -> dict[str, Any]:
        inj_mod = base_meta.get("injected_modality")
        targets_mod = bool(
            (fault is not None and fault.type != FailureType.NONE)
            or (base_meta.get("is_injected_fault", False) and inj_mod in (None, mod.value))
        )
        mod_meta: dict[str, Any] = {
            "natural_mtc_gap": (
                bool(base_meta.get("natural_mtc_gap", False))
                if mod == Modality.POWER
                else False
            ),
            "is_injected_fault": targets_mod,
            "injected_missing_ratio": (
                float(base_meta.get("injected_missing_ratio", 0.0))
                if targets_mod
                else 0.0
            ),
        }
        return mod_meta

    def evaluate(
        self,
        *,
        window_meta: dict[str, Any] | None = None,
        features: dict[str, float] | None = None,
        active_faults: dict[Modality, FaultSpec] | None = None,
        signals: dict[str, Any] | None = None,
    ) -> list[ModalityStatus]:
        t0 = time.perf_counter()
        meta = window_meta or {}
        faults = active_faults or {}
        sig_map = signals or {}

        batch_indices: list[int] = []
        batch_items: list[tuple[str, np.ndarray | None, dict[str, Any] | None]] = []
        for idx, mod in enumerate(PHYSICAL_MODALITIES):
            arr = sig_map.get(mod.value)
            if arr is not None:
                batch_indices.append(idx)
                batch_items.append(
                    (
                        mod.value,
                        np.asarray(arr),
                        self._modality_meta(meta, mod, faults.get(mod)),
                    )
                )

        batch_preds: dict[int, dict[str, Any]] = {}
        if batch_items:
            preds = self._model.predict_batch(batch_items)
            batch_preds = dict(zip(batch_indices, preds, strict=True))

        raw_w: dict[Modality, float] = {}
        items: list[ModalityStatus] = []
        for idx, mod in enumerate(PHYSICAL_MODALITIES):
            present = bool(meta.get(f"has_{mod.value}", True))
            fault = faults.get(mod)
            if idx in batch_preds:
                pred = batch_preds[idx]
                f_type = FailureType(pred["failure_type"])
                rel = float(pred["reliability"])
                # Explicit active DROPOUT fault overrides residual scale reliably
                if fault is not None and fault.type == FailureType.DROPOUT:
                    f_type = FailureType.DROPOUT
                    rel = 0.0
            elif fault is not None and fault.type != FailureType.NONE:
                f_type = fault.type
                rel = (
                    0.0
                    if f_type == FailureType.DROPOUT
                    else max(0.05, 1.0 - fault.severity)
                )
            elif not present:
                f_type = FailureType.DROPOUT
                rel = 0.0
            else:
                f_type = FailureType.NONE
                rel = 1.0

            is_missing = (not present) or (f_type == FailureType.DROPOUT) or (rel <= 0.01)
            availability = (
                Availability.MISSING
                if is_missing
                else Availability.DEGRADED
                if f_type != FailureType.NONE
                else Availability.OBSERVED
            )
            phase = RecoveryPhase.FAILED if is_missing else RecoveryPhase.HEALTHY
            raw_w[mod] = 0.0 if is_missing else rel
            items.append(
                ModalityStatus(
                    modality=mod,
                    availability=availability,
                    reliability=round(rel, 4),
                    failure_type=f_type,
                    recovery_phase=phase,
                    provenance=Provenance.OBSERVED,
                    weight=0.0,
                )
            )

        tot = sum(raw_w.values())
        out = [
            it.model_copy(
                update={"weight": round(raw_w[it.modality] / tot, 6) if tot > 0 else 0.0}
            )
            for it in items
        ]
        out.append(
            ModalityStatus(
                modality=Modality.MTCONNECT,
                availability=(
                    Availability.OBSERVED
                    if bool(meta.get("has_mtconnect", True))
                    else Availability.DEGRADED
                ),
                reliability=1.0 if bool(meta.get("has_mtconnect", True)) else 0.0,
                failure_type=FailureType.NONE,
                recovery_phase=RecoveryPhase.HEALTHY,
                provenance=Provenance.OBSERVED,
                weight=0.0,
            )
        )
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return out


def build_default_health_provider(model_dir: str | Path | None = None) -> HealthProvider:
    """Load SignalDNAHealthProvider from model_store; fall back to availability-only if missing."""
    try:
        return SignalDNAHealthProvider.from_model_store(model_dir=model_dir)
    except FileNotFoundError as exc:
        logger.warning(
            "Signal DNA model unavailable (%s); falling back to AvailabilityOnlyHealthProvider",
            exc,
        )
        return AvailabilityOnlyHealthProvider()
