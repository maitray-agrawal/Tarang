"""Leakage-free feature scaler strictly fit on TRAIN runs only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrainOnlyFeatureScaler:
    """Standardizes numeric model features using parameters fit strictly on `split == 'train'`.

    WARNING: An artifact fit on ALL non-empty outer `train` runs (such as `scaler_imi_vm20i.json`)
    is valid ONLY for final outer `train -> val / test` evaluation or deployment. Inside
    DEV group K-fold CV (where outer `train` runs serve as fold validation sets), pipelines
    MUST fit a fresh scaler strictly on each fold's `train_runs` (`ml/baselines.py` does this).
    """

    feature_columns: list[str]
    means: dict[str, float]
    stds: dict[str, float]
    fit_run_ids: list[str]
    fit_row_count: int
    config_hash: str

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        feature_columns: list[str],
        *,
        allowed_split: str = "train",
    ) -> TrainOnlyFeatureScaler:
        """Fit per-column mean/std strictly from rows belonging to ``allowed_split`` ('train')."""
        if df.empty:
            raise ValueError("Cannot fit TrainOnlyFeatureScaler on an empty DataFrame.")
        if "split" not in df.columns:
            raise ValueError("DataFrame must include 'split' column to enforce train-only fitting.")

        splits_present = sorted({str(s) for s in df["split"].unique()})
        if splits_present != [allowed_split]:
            raise ValueError(
                f"Leakage guard triggered: scaler.fit received splits={splits_present}, "
                f"expected strictly [{allowed_split!r}]."
            )

        missing_cols = [c for c in feature_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing feature columns for scaler fit: {missing_cols[:8]}")

        mat = df[feature_columns].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(mat)):
            raise ValueError("Non-finite values found in training matrix during scaler.fit.")

        means_arr = np.mean(mat, axis=0)
        stds_arr = np.std(mat, axis=0)
        # Guard zero-variance columns cleanly so standardization never produces NaN/Inf.
        stds_arr = np.where(stds_arr < 1e-9, 1.0, stds_arr)

        means = {col: float(means_arr[i]) for i, col in enumerate(feature_columns)}
        stds = {col: float(stds_arr[i]) for i, col in enumerate(feature_columns)}
        fit_run_ids = (
            sorted({str(r) for r in df["run_id"].unique()}) if "run_id" in df.columns else []
        )

        hash_payload = json.dumps(
            {
                "feature_columns": list(feature_columns),
                "fit_run_ids": fit_run_ids,
                "fit_row_count": int(len(df)),
                "means": {k: round(v, 10) for k, v in means.items()},
                "stds": {k: round(v, 10) for k, v in stds.items()},
            },
            sort_keys=True,
        )
        config_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]

        return cls(
            feature_columns=list(feature_columns),
            means=means,
            stds=stds,
            fit_run_ids=fit_run_ids,
            fit_row_count=int(len(df)),
            config_hash=config_hash,
        )

    def transform_array(self, df: pd.DataFrame) -> np.ndarray:
        """Transform feature columns into a standardized float32 NumPy matrix."""
        mat = df[self.feature_columns].to_numpy(dtype=np.float64, copy=True)
        mean_vec = np.array([self.means[c] for c in self.feature_columns], dtype=np.float64)
        std_vec = np.array([self.stds[c] for c in self.feature_columns], dtype=np.float64)
        scaled = (mat - mean_vec) / std_vec
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with ``feature_columns`` standardized in-place."""
        out = df.copy()
        scaled = self.transform_array(df)
        for idx, col in enumerate(self.feature_columns):
            out[col] = scaled[:, idx]
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler parameters and train provenance metadata."""
        return asdict(self)

    def save(self, path: Path) -> None:
        """Persist scaler parameters cleanly as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TrainOnlyFeatureScaler:
        """Load scaler parameters from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            feature_columns=list(payload["feature_columns"]),
            means={k: float(v) for k, v in payload["means"].items()},
            stds={k: float(v) for k, v in payload["stds"].items()},
            fit_run_ids=list(payload.get("fit_run_ids", [])),
            fit_row_count=int(payload.get("fit_row_count", 0)),
            config_hash=str(payload.get("config_hash", "")),
        )
