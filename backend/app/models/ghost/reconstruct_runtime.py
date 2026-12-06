"""Pure-NumPy runtime for Ghost Channel v2 temporary feature estimation & reveal.

Zero `torch` or `sklearn` dependencies. Loads pre-exported NumPy arrays from
`backend/model_store/reconstruction_v2.npz` and `reconstruction_meta.json`, maintains a
per-modality within-run healthy feature buffer, produces `running_mean_history` +
split-conformal 90% prediction intervals when a modality degrades/drops out, and enforces
that every inferred payload explicitly sets `observed=False` and `inferred=True`.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PHYSICAL_MODALITIES: tuple[str, ...] = ("vibration", "acoustic", "power")
BACKEND_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = BACKEND_DIR.parent


@dataclass(frozen=True)
class ReconstructionEstimate:
    """Temporary feature-level reconstruction output with 90% conformal bounds."""

    modality: str
    method: str
    observed: bool
    inferred: bool
    gap_length: int
    feature_names: tuple[str, ...]
    inferred_features: dict[str, float]
    interval_low: dict[str, float]
    interval_high: dict[str, float]
    primary_feature: str
    summary_value: float
    summary_low: float
    summary_high: float
    uncertainty: float

    def __post_init__(self) -> None:
        if self.inferred and self.observed:
            raise ValueError(
                "Invariant violated: inferred reconstruction cannot carry observed=True."
            )


@dataclass(frozen=True)
class RevealComparison:
    """Comparison of previous inferred estimate against newly observed sensor values."""

    modality: str
    window_id: str
    method: str
    gap_length: int
    primary_feature: str
    estimated_value: float
    observed_value: float
    interval_low: float
    interval_high: float
    primary_abs_error: float
    primary_inside_band: bool
    nrmse: float
    mae: float
    interval_hit_rate: float


def resolve_reconstruction_store(model_dir: str | Path | None = None) -> Path | None:
    """Resolve directory containing `reconstruction_v2.npz` and `reconstruction_meta.json`."""
    candidates: list[Path] = []
    if model_dir is not None and str(model_dir).strip():
        raw = Path(str(model_dir).strip())
        if ".." not in raw.parts:
            if raw.is_absolute():
                candidates.append(raw)
            else:
                candidates.extend([BACKEND_DIR / raw, Path.cwd() / raw, REPO_ROOT / raw])
    candidates.extend(
        [
            BACKEND_DIR / "model_store",
            Path.cwd() / "model_store",
            REPO_ROOT / "backend" / "model_store",
        ]
    )
    for c in candidates:
        if (c / "reconstruction_v2.npz").is_file() and (c / "reconstruction_meta.json").is_file():
            return c.resolve()
    return None


class NumpyReconstructionRuntime:
    """Pure-NumPy runtime applying the DEV-validated `history_hold_conformal` estimator."""

    def __init__(self, store_dir: Path | None = None) -> None:
        resolved = store_dir if store_dir is not None else resolve_reconstruction_store()
        if resolved is None:
            raise FileNotFoundError(
                "Missing reconstruction_v2.npz / reconstruction_meta.json under model_store"
            )
        self.store_dir = resolved
        meta_path = resolved / "reconstruction_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.global_method: str = str(self.meta.get("global_method", "history_hold_conformal"))
        self.arrays: dict[str, np.ndarray] = {}
        with np.load(resolved / "reconstruction_v2.npz") as zf:
            for key in zf.files:
                self.arrays[key] = np.asarray(zf[key], dtype=np.float64)

        self.modalities: dict[str, dict[str, Any]] = {}
        for mod in PHYSICAL_MODALITIES:
            m_meta = self.meta["modalities"][mod]
            self.modalities[mod] = {
                "method": str(m_meta["method"]),
                "k_history": int(m_meta["k_history"]),
                "feature_names": tuple(str(c) for c in m_meta["feature_names"]),
                "primary_feature": str(m_meta["primary_feature"]),
                "fallback_mean": self.arrays[f"{mod}__fallback_mean"],
                "feature_std": np.maximum(self.arrays[f"{mod}__feature_std"], 1e-6),
                "conformal_q90": self.arrays[f"{mod}__conformal_q90"],
                "empirical_coverage_g1": float(m_meta.get("empirical_coverage_g1", 0.89)),
            }

    def estimate_from_history(
        self,
        modality: str,
        history_rows: list[dict[str, float]] | deque[dict[str, float]],
        *,
        gap_length: int = 1,
    ) -> ReconstructionEstimate:
        """Compute `running_mean_history` + split-conformal 90% interval strictly in NumPy."""
        if modality not in self.modalities:
            raise ValueError(f"Unsupported modality for reconstruction: {modality!r}")
        cfg = self.modalities[modality]
        cols: tuple[str, ...] = cfg["feature_names"]
        k = cfg["k_history"]
        fallback_mean: np.ndarray = cfg["fallback_mean"]
        q90: np.ndarray = cfg["conformal_q90"]
        f_std: np.ndarray = cfg["feature_std"]

        recent = list(history_rows)[-k:] if history_rows else []
        if recent:
            rows = [
                [float(row.get(c, fallback_mean[j])) for j, c in enumerate(cols)]
                for row in recent
            ]
            mat = np.array(rows, dtype=np.float64)
            pred = np.mean(mat, axis=0)
        else:
            pred = fallback_mean.copy()

        low = pred - q90
        high = pred + q90

        # Compute clean bounded scalar uncertainty from mean normalized half-width & Empirical gap
        norm_hw = float(np.mean(q90 / f_std))
        unc = round(float(np.clip(norm_hw / (1.0 + norm_hw), 0.05, 0.99)), 4)

        inferred_map = {c: round(float(pred[j]), 6) for j, c in enumerate(cols)}
        low_map = {c: round(float(low[j]), 6) for j, c in enumerate(cols)}
        high_map = {c: round(float(high[j]), 6) for j, c in enumerate(cols)}
        p_feat = cfg["primary_feature"]

        return ReconstructionEstimate(
            modality=modality,
            method=self.global_method,
            observed=False,
            inferred=True,
            gap_length=max(1, int(gap_length)),
            feature_names=cols,
            inferred_features=inferred_map,
            interval_low=low_map,
            interval_high=high_map,
            primary_feature=p_feat,
            summary_value=inferred_map[p_feat],
            summary_low=low_map[p_feat],
            summary_high=high_map[p_feat],
            uncertainty=unc,
        )

    def compare_reveal(
        self,
        estimate: ReconstructionEstimate,
        observed_features: dict[str, float],
        *,
        window_id: str,
    ) -> RevealComparison:
        """Evaluate previous Ghost v2 estimate against newly observed clean features."""
        cfg = self.modalities[estimate.modality]
        cols = estimate.feature_names
        f_std = cfg["feature_std"]

        est_vec = np.array([estimate.inferred_features[c] for c in cols], dtype=np.float64)
        obs_vec = np.array(
            [float(observed_features.get(c, estimate.inferred_features[c])) for c in cols],
            dtype=np.float64,
        )
        lo_vec = np.array([estimate.interval_low[c] for c in cols], dtype=np.float64)
        hi_vec = np.array([estimate.interval_high[c] for c in cols], dtype=np.float64)

        sq_norm = ((obs_vec - est_vec) / f_std) ** 2
        nrmse = float(np.sqrt(np.mean(sq_norm)))
        mae = float(np.mean(np.abs(obs_vec - est_vec)))
        hits = (obs_vec >= lo_vec) & (obs_vec <= hi_vec)
        hit_rate = float(np.mean(hits))

        pf = estimate.primary_feature
        p_est = float(estimate.inferred_features[pf])
        p_obs = float(observed_features.get(pf, p_est))
        p_lo = float(estimate.interval_low[pf])
        p_hi = float(estimate.interval_high[pf])
        return RevealComparison(
            modality=estimate.modality,
            window_id=window_id,
            method=estimate.method,
            gap_length=estimate.gap_length,
            primary_feature=pf,
            estimated_value=round(p_est, 6),
            observed_value=round(p_obs, 6),
            interval_low=round(p_lo, 6),
            interval_high=round(p_hi, 6),
            primary_abs_error=round(abs(p_obs - p_est), 6),
            primary_inside_band=bool(p_lo <= p_obs <= p_hi),
            nrmse=round(nrmse, 6),
            mae=round(mae, 6),
            interval_hit_rate=round(hit_rate, 6),
        )
