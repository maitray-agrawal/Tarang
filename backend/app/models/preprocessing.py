"""Fold-local cutting-condition residualization and per-modality scaling (A1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PHYSICAL_MODALITIES: tuple[str, ...] = ("vibration", "acoustic", "power")
CUTTING_CONDITION_COLS: tuple[str, ...] = (
    "ctx_spindle_rpm_mean",
    "ctx_spindle_rpm_std",
    "ctx_feed_mm_s_mean",
    "ctx_feed_mm_s_std",
)


@dataclass
class FoldResidualizedPreprocessor:
    """Fits cutting-condition Ridge residualizer + modality scalers strictly on TRAIN runs."""

    groups: dict[str, list[str]]
    power_linked_cols: list[str]
    ridge_alpha: float = 10.0
    ctx_cols: list[str] = field(default_factory=list)
    ctx_scaler: StandardScaler | None = None
    ridge_by_mod: dict[str, Ridge] = field(default_factory=dict)
    scaler_by_mod: dict[str, StandardScaler] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        df_train: pd.DataFrame,
        groups: dict[str, list[str]],
        power_linked_cols: Sequence[str] = (),
        *,
        ridge_alpha: float = 10.0,
    ) -> FoldResidualizedPreprocessor:
        """Fit ctx_scaler, per-modality Ridge, and output StandardScalers on df_train ONLY."""
        ctx_cols = [c for c in CUTTING_CONDITION_COLS if c in df_train.columns]
        ctx_scaler: StandardScaler | None = None
        C_tr: np.ndarray | None = None
        if ctx_cols:
            ctx_scaler = StandardScaler()
            C_tr = ctx_scaler.fit_transform(df_train[ctx_cols].to_numpy(dtype=np.float64))

        ridge_by_mod: dict[str, Ridge] = {}
        scaler_by_mod: dict[str, StandardScaler] = {}
        for mod in PHYSICAL_MODALITIES:
            cols = groups[mod]
            Y_tr = df_train[cols].to_numpy(dtype=np.float64)
            if C_tr is not None:
                ridge = Ridge(alpha=ridge_alpha)
                ridge.fit(C_tr, Y_tr)
                pred = np.asarray(ridge.predict(C_tr)).reshape(Y_tr.shape)
                resid = Y_tr - pred
                ridge_by_mod[mod] = ridge
            else:
                resid = Y_tr
            sc = StandardScaler()
            sc.fit(resid)
            scaler_by_mod[mod] = sc

        return cls(
            groups={k: list(v) for k, v in groups.items()},
            power_linked_cols=list(power_linked_cols),
            ridge_alpha=ridge_alpha,
            ctx_cols=ctx_cols,
            ctx_scaler=ctx_scaler,
            ridge_by_mod=ridge_by_mod,
            scaler_by_mod=scaler_by_mod,
        )

    def transform(
        self,
        df: pd.DataFrame,
        *,
        drop_modalities: Sequence[str] = (),
    ) -> dict[str, np.ndarray]:
        """Residualize and scale each physical modality; zero out any dropped modality."""
        dropped = set(drop_modalities)
        C: np.ndarray | None = None
        if self.ctx_scaler is not None and self.ctx_cols:
            C = self.ctx_scaler.transform(df[self.ctx_cols].to_numpy(dtype=np.float64))

        out: dict[str, np.ndarray] = {}
        for mod in PHYSICAL_MODALITIES:
            cols = self.groups[mod]
            if mod in dropped:
                out[mod] = np.zeros((len(df), len(cols)), dtype=np.float32)
                continue
            Y = df[cols].to_numpy(dtype=np.float64)
            if C is not None and mod in self.ridge_by_mod:
                pred = np.asarray(self.ridge_by_mod[mod].predict(C)).reshape(Y.shape)
                resid = Y - pred
            else:
                resid = Y
            out[mod] = self.scaler_by_mod[mod].transform(resid).astype(np.float32)
        return out

    def transform_block(
        self,
        modality: str,
        Y_mod: np.ndarray,
        C_ctx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform a single modality feature array (e.g., cached corrupted features)."""
        Y = np.asarray(Y_mod, dtype=np.float64)
        if C_ctx is not None and self.ctx_scaler is not None and modality in self.ridge_by_mod:
            C_s = self.ctx_scaler.transform(np.asarray(C_ctx, dtype=np.float64))
            pred = np.asarray(self.ridge_by_mod[modality].predict(C_s)).reshape(Y.shape)
            resid = Y - pred
        else:
            resid = Y
        return self.scaler_by_mod[modality].transform(resid).astype(np.float32)
