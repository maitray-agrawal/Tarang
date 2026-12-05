"""Signal DNA sensor-health scoring and failure-type diagnosis."""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover

    def threadpool_limits(*_args: Any, **_kwargs: Any) -> Any:
        return nullcontext()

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

# Power (MTConnect ~7 Hz watts) drops value-variance flatline/stale features because clean
# controller watts exhibit natural constant plateaus; instead it tracks polling integrity.
POWER_SIGNAL_DNA_FEATURE_NAMES: tuple[str, ...] = (
    "missing_ratio",
    "pwr_sample_count",
    "pwr_gap_ratio",
    "time_since_last_sample_s",
    "sample_jitter_s",
    "clip_ratio",
    "noise_floor_shift",
    "drift_mean_z",
    "drift_slope_z",
    "ks_stat",
    "natural_gap_flag",
)

POWER_SIGNAL_DNA_CLASSES: tuple[str, ...] = (
    FailureType.NONE.value,
    FailureType.DROPOUT.value,
    FailureType.INTERMITTENT.value,
    FailureType.STALE.value,
    FailureType.DRIFT.value,
    FailureType.SATURATION.value,
    FailureType.NOISE.value,
)


def feature_names_for_modality(modality: str | None) -> tuple[str, ...]:
    """Return ordered Signal DNA feature names for a modality."""
    if modality == Modality.POWER.value:
        return POWER_SIGNAL_DNA_FEATURE_NAMES
    return SIGNAL_DNA_FEATURE_NAMES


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


def _extract_power_timing_features(
    *,
    arr_size: int,
    valid_count: int,
    nan_frac: float,
    natural_gap: bool,
    explicit_missing: float,
    meta: dict[str, Any],
) -> dict[str, float]:
    """Compute MTConnect ~7 Hz power polling integrity features cleanly."""
    win_dur = float(meta.get("window_duration_s", 1.0))
    nominal_hz = float(meta.get("nominal_power_hz", 6.86))
    expected_samples = max(1.0, nominal_hz * win_dur)
    t_end_s = float(meta.get("t_end_s", win_dur))

    sample_times_raw = meta.get("sample_times")
    if sample_times_raw is not None:
        st = np.asarray(sample_times_raw, dtype=np.float64)
        st = st[np.isfinite(st)]
        sample_count = float(meta.get("pwr_sample_count", st.size))
        gap_ratio = float(
            meta.get("pwr_gap_ratio", np.clip(1.0 - sample_count / expected_samples, 0.0, 1.0))
        )
        if st.size > 0:
            default_tsls = max(0.0, t_end_s - float(np.max(st)))
        else:
            last_prior = meta.get("last_prior_sample_s")
            default_tsls = (
                min(30.0, max(win_dur, t_end_s - float(last_prior)))
                if last_prior is not None
                else min(30.0, win_dur + 1.0)
            )
        tsls = float(meta.get("pwr_time_since_last_sample_s", default_tsls))
        if st.size >= 3:
            default_jitter = float(np.std(np.diff(np.sort(st))))
        elif st.size == 2:
            default_jitter = abs(float(st[1] - st[0]) - (1.0 / nominal_hz))
        else:
            default_jitter = 0.0
        jitter = float(meta.get("pwr_sample_jitter_s", default_jitter))
    else:
        fallback_count = 0.0 if (natural_gap or arr_size == 0) else min(7.0, float(valid_count))
        sample_count = float(meta.get("pwr_sample_count", fallback_count))
        gap_ratio = float(
            meta.get("pwr_gap_ratio", np.clip(1.0 - sample_count / expected_samples, 0.0, 1.0))
        )
        default_tsls = (
            min(30.0, win_dur + 0.5)
            if sample_count <= 0.0
            else min(win_dur, 0.5 / max(1.0, sample_count))
        )
        tsls = float(meta.get("pwr_time_since_last_sample_s", default_tsls))
        default_jitter = 0.015 if sample_count >= 3 else 0.0
        jitter = float(meta.get("pwr_sample_jitter_s", default_jitter))

    miss_est = max(explicit_missing, nan_frac)
    if arr_size == 0 and not natural_gap:
        miss_est = 1.0
    return {
        "missing_ratio": float(np.clip(miss_est, 0.0, 1.0)),
        "pwr_sample_count": float(max(0.0, sample_count)),
        "pwr_gap_ratio": float(np.clip(gap_ratio, 0.0, 1.0)),
        "time_since_last_sample_s": float(np.clip(tsls, 0.0, 30.0)),
        "sample_jitter_s": float(np.clip(jitter, 0.0, 5.0)),
    }


def extract_signal_dna_features(
    signal: np.ndarray | None,
    *,
    ref_stats: ModalityReferenceStats | None = None,
    meta: dict[str, Any] | None = None,
    modality: str | None = None,
) -> dict[str, float]:
    """Compute interpretable physical health descriptors for one modality window."""
    m = meta or {}
    natural_gap = bool(m.get("natural_mtc_gap", False))
    explicit_missing = float(m.get("injected_missing_ratio", 0.0))
    is_power = modality == Modality.POWER.value

    if signal is None or np.asarray(signal).size == 0:
        is_drop = 0.0 if (natural_gap and not m.get("is_injected_fault", False)) else 1.0
        if is_power:
            timing = _extract_power_timing_features(
                arr_size=0,
                valid_count=0,
                nan_frac=is_drop,
                natural_gap=natural_gap,
                explicit_missing=explicit_missing,
                meta=m,
            )
            return {
                **timing,
                "clip_ratio": 0.0,
                "noise_floor_shift": -5.0 if is_drop else 0.0,
                "drift_mean_z": 0.0,
                "drift_slope_z": 0.0,
                "ks_stat": 1.0 if is_drop else 0.0,
                "natural_gap_flag": 1.0 if natural_gap else 0.0,
            }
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
        if is_power:
            timing = _extract_power_timing_features(
                arr_size=n,
                valid_count=0,
                nan_frac=1.0,
                natural_gap=natural_gap,
                explicit_missing=explicit_missing,
                meta=m,
            )
            return {
                **timing,
                "missing_ratio": 1.0,
                "clip_ratio": 0.0,
                "noise_floor_shift": -5.0,
                "drift_mean_z": 0.0,
                "drift_slope_z": 0.0,
                "ks_stat": 1.0,
                "natural_gap_flag": 1.0 if natural_gap else 0.0,
            }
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

    exact_zero_frac = float(np.mean(valid == 0.0))
    miss_est = max(explicit_missing, nan_frac)
    if exact_zero_frac > 0.99:
        miss_est = max(miss_est, 1.0)
    elif exact_zero_frac >= 0.12 and not natural_gap and np.std(valid) > 0:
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
    ptp = float(np.ptp(valid))
    if max_abs > 1e-6 and ptp > 1e-6 * max_abs:
        near_rail = np.abs(np.abs(valid) - max_abs) <= (1e-3 * max_abs)
        clip_ratio = float(np.mean(near_rail))
        if int(np.sum(near_rail)) <= 2 and n >= 16:
            clip_ratio = 0.0
    else:
        # Constant/plateau signals have near-zero peak-to-peak range and are not rail clipping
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

    if is_power:
        timing = _extract_power_timing_features(
            arr_size=n,
            valid_count=int(valid.size),
            nan_frac=nan_frac,
            natural_gap=natural_gap,
            explicit_missing=explicit_missing,
            meta=m,
        )
        return {
            **timing,
            "missing_ratio": float(np.clip(max(timing["missing_ratio"], miss_est), 0.0, 1.0)),
            "clip_ratio": float(np.clip(clip_ratio, 0.0, 1.0)),
            "noise_floor_shift": noise_shift,
            "drift_mean_z": drift_mean_z,
            "drift_slope_z": drift_slope_z,
            "ks_stat": float(np.clip(ks, 0.0, 1.0)),
            "natural_gap_flag": 1.0 if natural_gap else 0.0,
        }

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


def _vectorize_dna_features(
    feats: dict[str, float],
    feature_names: tuple[str, ...] = SIGNAL_DNA_FEATURE_NAMES,
) -> np.ndarray:
    return np.array([float(feats[k]) for k in feature_names], dtype=np.float64)


def binary_ece(y_binary: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute binary 15-bin Expected Calibration Error for P(healthy | x)."""
    y = np.asarray(y_binary, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = float(y.size)
    for m in range(n_bins):
        lo, hi = float(edges[m]), float(edges[m + 1])
        mask = (p >= lo) & (p <= hi) if m == 0 else (p > lo) & (p <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            total += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(total)


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def apply_calibrator(
    calibrator: IsotonicRegression | LogisticRegression | None,
    method: str,
    raw_p_healthy: np.ndarray,
) -> np.ndarray:
    """Map raw classifier P(none) scores through a validation-fitted calibrator."""
    p = np.clip(np.asarray(raw_p_healthy, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    if calibrator is None or method == "identity":
        return p
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        if isinstance(calibrator, IsotonicRegression):
            return np.clip(calibrator.predict(p), 0.0, 1.0)
    if method == "platt":
        from sklearn.linear_model import LogisticRegression

        if isinstance(calibrator, LogisticRegression):
            return np.clip(calibrator.predict_proba(_logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0)
    return p


def select_clean_fpr_threshold(
    clean_probs: np.ndarray,
    *,
    max_clean_fpr: float = 0.05,
    fallback: float = 0.5,
) -> float:
    """Pick largest cutoff tau (flag iff P(healthy) < tau) keeping clean FPR <= max_clean_fpr."""
    arr = np.sort(np.asarray(clean_probs, dtype=np.float64))
    if arr.size == 0:
        return float(fallback)
    # Candidate cutoffs placed mid-way or slightly below observed clean probabilities
    candidates = sorted(
        {
            0.0,
            *[max(0.0, float(v) - 1e-6) for v in np.unique(arr)],
            *np.linspace(0.05, 0.95, 91).tolist(),
        },
        reverse=True,
    )
    for thr in candidates:
        fpr = float(np.mean(arr < thr))
        if fpr <= max_clean_fpr + 1e-12:
            return round(float(np.clip(thr, 0.0, 0.99)), 6)
    return round(float(max(0.0, float(np.quantile(arr, max_clean_fpr)) - 1e-6)), 6)


def fit_reliability_calibrator(
    raw_p_healthy: np.ndarray,
    y_healthy: np.ndarray,
    *,
    method: str = "auto",
    max_clean_fpr: float = 0.05,
) -> tuple[IsotonicRegression | LogisticRegression | None, str, float, dict[str, float]]:
    """Fit Platt / isotonic calibration on validation-fold OOF P(none) & select <=5% FPR cutoff."""
    raw = np.clip(np.asarray(raw_p_healthy, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    y_bin = np.asarray(y_healthy, dtype=np.int64)
    if len(set(y_bin.tolist())) < 2:
        return None, "identity", 0.5, {"raw_ece": 0.0, "calibrated_ece": 0.0}

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, y_bin)
    iso_probs = apply_calibrator(iso, "isotonic", raw)

    lr = LogisticRegression(C=10.0, max_iter=1000)
    lr.fit(_logit(raw).reshape(-1, 1), y_bin)
    platt_probs = apply_calibrator(lr, "platt", raw)

    raw_ece = binary_ece(y_bin, raw)
    iso_ece = binary_ece(y_bin, iso_probs)
    platt_ece = binary_ece(y_bin, platt_probs)

    if method == "isotonic" or (method == "auto" and iso_ece <= platt_ece):
        chosen_cal, chosen_name, cal_probs, cal_ece = iso, "isotonic", iso_probs, iso_ece
    else:
        chosen_cal, chosen_name, cal_probs, cal_ece = lr, "platt", platt_probs, platt_ece

    thr = select_clean_fpr_threshold(cal_probs[y_bin == 1], max_clean_fpr=max_clean_fpr)
    return (
        chosen_cal,
        chosen_name,
        thr,
        {
            "raw_ece": round(raw_ece, 6),
            "isotonic_ece": round(iso_ece, 6),
            "platt_ece": round(platt_ece, 6),
            "calibrated_ece": round(cal_ece, 6),
        },
    )


class SignalDNAModel:
    """Per-modality Signal DNA fault classifier + validation-calibrated P(healthy) estimator."""

    def __init__(
        self,
        *,
        ref_stats_by_mod: dict[str, ModalityReferenceStats],
        clf_by_mod: dict[str, HistGradientBoostingClassifier],
        calibrator_by_mod: dict[str, IsotonicRegression | LogisticRegression | None] | None = None,
        calibrator_method_by_mod: dict[str, str] | None = None,
        threshold_by_mod: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.ref_stats_by_mod = ref_stats_by_mod
        self.clf_by_mod = clf_by_mod
        self.calibrator_by_mod = calibrator_by_mod or {m: None for m in clf_by_mod}
        self.calibrator_method_by_mod = calibrator_method_by_mod or {
            m: "identity" for m in clf_by_mod
        }
        self.threshold_by_mod = threshold_by_mod or {m: 0.5 for m in clf_by_mod}
        self.seed = seed

    @classmethod
    def fit(
        cls,
        *,
        X_by_mod: dict[str, np.ndarray],
        y_by_mod: dict[str, list[str]],
        ref_stats_by_mod: dict[str, ModalityReferenceStats],
        calibrator_by_mod: dict[str, IsotonicRegression | LogisticRegression | None] | None = None,
        calibrator_method_by_mod: dict[str, str] | None = None,
        threshold_by_mod: dict[str, float] | None = None,
        seed: int = 42,
    ) -> SignalDNAModel:
        """Fit per-modality fault-type classifiers strictly on TRAIN examples."""
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf_by_mod: dict[str, HistGradientBoostingClassifier] = {}
        for mod, X_mod in X_by_mod.items():
            clf = HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=100,
                learning_rate=0.08,
                l2_regularization=1.0,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=seed,
            )
            clf.fit(X_mod, np.asarray(y_by_mod[mod], dtype=object))
            clf_by_mod[mod] = clf
        return cls(
            ref_stats_by_mod=ref_stats_by_mod,
            clf_by_mod=clf_by_mod,
            calibrator_by_mod=calibrator_by_mod,
            calibrator_method_by_mod=calibrator_method_by_mod,
            threshold_by_mod=threshold_by_mod,
            seed=seed,
        )

    def raw_p_healthy(
        self, modality: str, X_mod: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return (raw_p_none, probs_matrix, class_names) from a modality's classifier."""
        clf = self.clf_by_mod[modality]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
        with threadpool_limits(limits=1):
            probs = clf.predict_proba(X_mod)
        cls_list = [str(c) for c in clf.classes_]
        if FailureType.NONE.value in cls_list:
            p_none = probs[:, cls_list.index(FailureType.NONE.value)]
        else:
            p_none = np.full(X_mod.shape[0], 0.5, dtype=np.float64)
        return p_none, probs, cls_list

    def predict_one(
        self,
        modality: str,
        signal: np.ndarray | None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Predict failure type and calibrated P(healthy) reliability in [0, 1]."""
        return self.predict_batch([(modality, signal, meta)])[0]

    def predict_batch(
        self,
        items: list[tuple[str, np.ndarray | None, dict[str, Any] | None]],
    ) -> list[dict[str, Any]]:
        """Vectorized batch Signal DNA prediction grouped per modality feature schema."""
        results: list[dict[str, Any] | None] = [None] * len(items)
        by_mod: dict[str, list[tuple[int, dict[str, float], np.ndarray]]] = {}

        for idx, (modality, signal, meta) in enumerate(items):
            m = meta or {}
            ref = self.ref_stats_by_mod.get(modality)
            feats = extract_signal_dna_features(
                signal, ref_stats=ref, meta=m, modality=modality
            )
            if (
                modality == Modality.POWER.value
                and m.get("natural_mtc_gap", False)
                and not m.get("is_injected_fault", False)
                and float(m.get("injected_missing_ratio", 0.0)) == 0.0
            ):
                if signal is None or np.asarray(signal).size == 0 or np.all(np.isfinite(signal)):
                    p_nat = 0.92
                    if modality in self.clf_by_mod:
                        vec_nat = _vectorize_dna_features(
                            feats, feature_names_for_modality(modality)
                        ).reshape(1, -1)
                        p_none_nat, _, _ = self.raw_p_healthy(modality, vec_nat)
                        p_nat = float(
                            apply_calibrator(
                                self.calibrator_by_mod.get(modality),
                                self.calibrator_method_by_mod.get(modality, "identity"),
                                p_none_nat,
                            )[0]
                        )
                    results[idx] = {
                        "failure_type": FailureType.NONE.value,
                        "reliability": round(float(np.clip(p_nat, 0.0, 1.0)), 4),
                        "natural_gap_protected": True,
                        "features": feats,
                    }
                    continue

            vec = _vectorize_dna_features(feats, feature_names_for_modality(modality))
            by_mod.setdefault(modality, []).append((idx, feats, vec))

        for modality, bucket in by_mod.items():
            mat = np.vstack([row[2] for row in bucket])
            p_none, probs, cls_list = self.raw_p_healthy(modality, mat)
            cal_rels = apply_calibrator(
                self.calibrator_by_mod.get(modality),
                self.calibrator_method_by_mod.get(modality, "identity"),
                p_none,
            )
            thr = float(self.threshold_by_mod.get(modality, 0.5))
            non_none_indices = [
                i for i, cname in enumerate(cls_list) if cname != FailureType.NONE.value
            ]

            for row_i, (orig_i, feats, _vec) in enumerate(bucket):
                rel = float(np.clip(cal_rels[row_i], 0.0, 1.0))
                if feats["missing_ratio"] >= 0.99:
                    pred_type = FailureType.DROPOUT.value
                    rel = 0.0
                elif rel < thr and non_none_indices:
                    sub_p = probs[row_i, non_none_indices]
                    pred_type = cls_list[non_none_indices[int(np.argmax(sub_p))]]
                    if pred_type == FailureType.DROPOUT.value:
                        rel = 0.0
                else:
                    pred_type = FailureType.NONE.value

                results[orig_i] = {
                    "failure_type": pred_type,
                    "reliability": round(rel, 4),
                    "natural_gap_protected": False,
                    "features": feats,
                }

        return [r for r in results if r is not None]

    def save(self, path: Path) -> None:
        """Persist SignalDNAModel artifact with joblib."""
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SignalDNAModel:
        """Load persisted SignalDNAModel artifact and enforce single-thread inference."""
        import joblib

        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SignalDNAModel in {path}, got {type(obj)}")
        for clf in obj.clf_by_mod.values():
            if hasattr(clf, "n_jobs"):
                clf.n_jobs = 1
        return obj


def resolve_signal_dna_model_path(model_dir: str | Path | None = None) -> Path | None:
    """Resolve fixed `signal_dna.joblib` safely without traversal or arbitrary paths."""
    candidates: list[Path] = []
    if model_dir is not None and str(model_dir).strip():
        raw_str = str(model_dir).strip()
        raw = Path(raw_str)
        if ".." in raw.parts:
            logger.warning("Rejected path traversal in MODEL_DIR=%r", raw_str)
            return None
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
        resolved = cand.resolve()
        if resolved.name == "signal_dna.joblib" and resolved.is_file():
            return resolved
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
        features: dict[str, float] | None = None,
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
        if mod == Modality.POWER:
            feat_map = features or {}
            for key in (
                "pwr_sample_count",
                "pwr_gap_ratio",
                "pwr_time_since_last_sample_s",
                "pwr_sample_jitter_s",
            ):
                if key in base_meta:
                    mod_meta[key] = float(base_meta[key])
                elif key in feat_map and np.isfinite(feat_map[key]):
                    mod_meta[key] = float(feat_map[key])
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
                        self._modality_meta(meta, mod, faults.get(mod), features=features),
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
    """Load SignalDNAHealthProvider from model_store; fall back to availability-only."""
    try:
        return SignalDNAHealthProvider.from_model_store(model_dir=model_dir)
    except Exception as exc:  # noqa: BLE001 - intentional safe fallback on corrupt/missing model
        logger.warning(
            "Signal DNA model unreadable/missing (%s); falling back cleanly",
            exc,
        )
        return AvailabilityOnlyHealthProvider()
