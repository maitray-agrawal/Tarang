"""Pure-NumPy zero-torch TARANG multimodal inference & calibration runtime."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf

PHYSICAL_MODALITIES: tuple[str, str, str] = ("vibration", "acoustic", "power")
DEFAULT_LABELS: tuple[str, str, str] = ("normal", "abnormal", "defective_tool")
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean(np.square(x - mean), axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x * _INV_SQRT2))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return np.where(
        x_clip >= 0.0,
        1.0 / (1.0 + np.exp(-x_clip)),
        np.exp(x_clip) / (1.0 + np.exp(x_clip)),
    )


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=axis, keepdims=True), 1e-12)


def apply_temperature_np(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale 3-class probabilities cleanly in log-space without importing torch."""
    t = max(1e-3, float(temperature))
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return _softmax(np.log(p) / t, axis=-1)


class NumpyPreprocessor:
    """Pure-NumPy replication of FoldResidualizedPreprocessor."""

    def __init__(self, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> None:
        self.groups: dict[str, list[str]] = {
            m: [str(c) for c in meta["groups"][m]] for m in PHYSICAL_MODALITIES
        }
        self.ctx_cols: list[str] = [str(c) for c in meta.get("ctx_cols", [])]
        self.ctx_mean = (
            np.asarray(arrays["ctx_scaler_mean"], dtype=np.float64)
            if "ctx_scaler_mean" in arrays
            else None
        )
        self.ctx_scale = (
            np.asarray(arrays["ctx_scaler_scale"], dtype=np.float64)
            if "ctx_scaler_scale" in arrays
            else None
        )
        self.ridge_coef = {
            m: np.asarray(arrays[f"ridge_coef_{m}"], dtype=np.float64)
            for m in PHYSICAL_MODALITIES
            if f"ridge_coef_{m}" in arrays
        }
        self.ridge_intercept = {
            m: np.asarray(arrays[f"ridge_intercept_{m}"], dtype=np.float64)
            for m in PHYSICAL_MODALITIES
            if f"ridge_intercept_{m}" in arrays
        }
        self.mod_mean = {
            m: np.asarray(arrays[f"mod_scaler_mean_{m}"], dtype=np.float64)
            for m in PHYSICAL_MODALITIES
        }
        self.mod_scale = {
            m: np.asarray(arrays[f"mod_scaler_scale_{m}"], dtype=np.float64)
            for m in PHYSICAL_MODALITIES
        }

    def transform_feature_rows(
        self,
        feature_rows: Sequence[Mapping[str, float]],
        *,
        drop_modalities: Sequence[str] = (),
    ) -> dict[str, np.ndarray]:
        """Transform list of window feature dicts into residualized, scaled numpy arrays."""
        n = len(feature_rows)
        dropped = set(drop_modalities)
        c_scaled: np.ndarray | None = None
        if self.ctx_cols and self.ctx_mean is not None and self.ctx_scale is not None:
            c_raw = np.array(
                [[float(r.get(c, 0.0)) for c in self.ctx_cols] for r in feature_rows],
                dtype=np.float64,
            )
            ctx_den = np.where(self.ctx_scale == 0.0, 1.0, self.ctx_scale)
            c_scaled = (c_raw - self.ctx_mean) / ctx_den

        out: dict[str, np.ndarray] = {}
        for mod in PHYSICAL_MODALITIES:
            cols = self.groups[mod]
            if mod in dropped:
                out[mod] = np.zeros((n, len(cols)), dtype=np.float32)
                continue
            y_raw = np.array(
                [[float(r.get(c, 0.0)) for c in cols] for r in feature_rows],
                dtype=np.float64,
            )
            if c_scaled is not None and mod in self.ridge_coef:
                pred = c_scaled @ self.ridge_coef[mod].T + self.ridge_intercept[mod]
                resid = y_raw - pred.reshape(y_raw.shape)
            else:
                resid = y_raw
            scale = np.where(self.mod_scale[mod] == 0.0, 1.0, self.mod_scale[mod])
            out[mod] = ((resid - self.mod_mean[mod]) / scale).astype(np.float32)
        return out


class NumpyTarangModel:
    """Single pure-NumPy seed replica of TarangFusionNet matching PyTorch eval() within 1e-6."""

    def __init__(self, weights: Mapping[str, np.ndarray], prefix: str = "") -> None:
        self.w = {
            k[len(prefix) :]: np.asarray(v, dtype=np.float64)
            for k, v in weights.items()
            if k.startswith(prefix)
        }

    def forward(
        self,
        x_by_mod: Mapping[str, np.ndarray],
        reliabilities: np.ndarray,
        avail_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        eff_mask = np.asarray(avail_mask, dtype=np.float64).copy()
        eff_rel = np.clip(
            np.nan_to_num(
                np.asarray(reliabilities, dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        )
        batch_size = int(eff_mask.shape[0])

        emb_list: list[np.ndarray] = []
        for m_idx, mod in enumerate(PHYSICAL_MODALITIES):
            t_in = np.asarray(x_by_mod[mod], dtype=np.float64)
            row_finite = np.all(np.isfinite(t_in), axis=-1)
            safe_t = np.nan_to_num(t_in, nan=0.0, posinf=0.0, neginf=0.0)
            row_bounded = (
                np.max(np.abs(safe_t), axis=-1) <= 1e6 if safe_t.size > 0 else row_finite
            )
            valid_mod = row_finite & row_bounded
            safe_t = np.where(valid_mod[:, None], safe_t, 0.0)
            eff_mask[:, m_idx] = np.where(valid_mod, eff_mask[:, m_idx], 0.0)
            eff_rel[:, m_idx] = np.where(valid_mod, eff_rel[:, m_idx], 0.0)

            p = f"encoders.encoders.{mod}.net."
            h = _linear(safe_t, self.w[f"{p}0.weight"], self.w[f"{p}0.bias"])
            h = _layer_norm(h, self.w[f"{p}1.weight"], self.w[f"{p}1.bias"])
            h = _gelu(h)
            h = _linear(h, self.w[f"{p}4.weight"], self.w[f"{p}4.bias"])
            h = _layer_norm(h, self.w[f"{p}5.weight"], self.w[f"{p}5.bias"])
            emb_list.append(h)

        stacked_e = np.stack(emb_list, axis=1)  # [B, 3, D]
        rel = np.clip(eff_rel, 1e-4, 1.0)
        gate_in = np.concatenate([rel[:, :, None], stacked_e], axis=-1)

        slope = float(_softplus(self.w["fusion.raw_rel_slope"]) + 2.5)
        g0 = _gelu(
            _linear(gate_in, self.w["fusion.gate_mlp.0.weight"], self.w["fusion.gate_mlp.0.bias"])
        )
        g_out = _linear(g0, self.w["fusion.gate_mlp.3.weight"], self.w["fusion.gate_mlp.3.bias"])
        g_out = np.squeeze(g_out, axis=-1)
        logits = slope * np.log(rel) + 0.5 * np.tanh(g_out)

        mask_bool = eff_mask > 0.5
        logits = np.where(mask_bool, logits, -1e9)
        weights = _softmax(logits, axis=-1) * mask_bool.astype(np.float64)
        row_sum = np.sum(weights, axis=-1, keepdims=True)
        weights = np.where(row_sum > 0.0, weights / np.maximum(row_sum, 1e-12), weights)

        z = np.sum(weights[:, :, None] * stacked_e, axis=1)

        hs = _linear(z, self.w["head.shared.0.weight"], self.w["head.shared.0.bias"])
        hs = _layer_norm(hs, self.w["head.shared.1.weight"], self.w["head.shared.1.bias"])
        hs = _gelu(hs)

        logit_nn = np.squeeze(
            _linear(
                hs,
                self.w["head.not_normal_head.weight"],
                self.w["head.not_normal_head.bias"],
            ),
            axis=-1,
        )
        logit_sub = np.squeeze(
            _linear(
                hs,
                self.w["head.subtype_head.weight"],
                self.w["head.subtype_head.bias"],
            ),
            axis=-1,
        )
        p_nn = _sigmoid(logit_nn)
        p_abn_cond = _sigmoid(logit_sub)
        probs = np.stack([1.0 - p_nn, p_nn * p_abn_cond, p_nn * (1.0 - p_abn_cond)], axis=-1)
        probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)

        all_missing = np.sum(mask_bool, axis=-1) == 0
        if np.any(all_missing):
            uniform = np.full((batch_size, 3), 1.0 / 3.0, dtype=np.float64)
            probs = np.where(all_missing[:, None], uniform, probs)
            weights = np.where(all_missing[:, None], 0.0, weights)

        return {
            "probs": probs,
            "weights": weights,
            "z": z,
            "eff_mask": eff_mask,
            "eff_rel": eff_rel,
        }


class NumpyTarangEnsemble:
    """Loaded pure-NumPy 5-seed ensemble + preprocessing + calibration + OOD + abstention."""

    def __init__(
        self,
        *,
        models: list[NumpyTarangModel],
        preprocessor: NumpyPreprocessor,
        ood_arrays: Mapping[str, np.ndarray],
        config: Mapping[str, Any],
    ) -> None:
        self.models = models
        self.preprocessor = preprocessor
        self.config = dict(config)
        self.temperature = float(config["deploy_temperature"])
        self.health_threshold = float(config["thresholds"]["sensor_health_min"])
        self.ood_means = {
            m: np.asarray(ood_arrays[f"mean_{m}"], dtype=np.float64) for m in PHYSICAL_MODALITIES
        }
        self.ood_precisions = {
            m: np.asarray(ood_arrays[f"precision_{m}"], dtype=np.float64)
            for m in PHYSICAL_MODALITIES
        }
        self.ood_dims = {m: int(self.ood_means[m].shape[0]) for m in PHYSICAL_MODALITIES}

    @classmethod
    def load(cls, bundle_dir: Path) -> NumpyTarangEnsemble:
        cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
        weights_npz = dict(np.load(bundle_dir / "weights.npz"))
        prep_npz = dict(np.load(bundle_dir / "preprocessing.npz"))
        ood_npz = dict(np.load(bundle_dir / "ood_stats.npz"))

        models = [
            NumpyTarangModel(weights_npz, prefix=f"seed_{idx}__")
            for idx in range(len(cfg["seeds"]))
        ]
        prep = NumpyPreprocessor(prep_npz, cfg["preprocessing_meta"])
        return cls(models=models, preprocessor=prep, ood_arrays=ood_npz, config=cfg)

    def ood_distance(
        self, x_by_mod: Mapping[str, np.ndarray], avail_mask: np.ndarray
    ) -> np.ndarray:
        n = int(avail_mask.shape[0])
        sq_sum = np.zeros(n, dtype=np.float64)
        n_avail = np.zeros(n, dtype=np.float64)
        for m_idx, mod in enumerate(PHYSICAL_MODALITIES):
            x_arr = np.nan_to_num(
                np.asarray(x_by_mod[mod], dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6
            )
            diff = x_arr - self.ood_means[mod]
            quad = np.sum((diff @ self.ood_precisions[mod]) * diff, axis=1)
            d_norm_sq = np.maximum(0.0, quad) / max(1, self.ood_dims[mod])
            mask_m = (avail_mask[:, m_idx] > 0.5).astype(np.float64)
            sq_sum += mask_m * d_norm_sq
            n_avail += mask_m
        return np.sqrt(sq_sum / np.maximum(1.0, n_avail))

    def predict_tensors(
        self,
        x_by_mod: Mapping[str, np.ndarray],
        reliabilities: np.ndarray,
        avail_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        seed_probs = []
        seed_weights = []
        eff_mask = np.asarray(avail_mask, dtype=np.float64)
        eff_rel = np.asarray(reliabilities, dtype=np.float64)
        for mdl in self.models:
            out = mdl.forward(x_by_mod, reliabilities, avail_mask)
            seed_probs.append(out["probs"])
            seed_weights.append(out["weights"])
            eff_mask = out["eff_mask"]
            eff_rel = out["eff_rel"]
        raw_probs = np.mean(seed_probs, axis=0)
        weights = np.mean(seed_weights, axis=0)
        cal_probs = apply_temperature_np(raw_probs, self.temperature)
        ood_dist = self.ood_distance(x_by_mod, eff_mask)

        norm_entropy = -np.sum(
            cal_probs * np.log(np.clip(cal_probs, 1e-12, 1.0)), axis=-1
        ) / math.log(len(DEFAULT_LABELS))
        healthy_avail = np.sum(
            (eff_mask > 0.5) & (eff_rel >= self.health_threshold), axis=1
        )
        abstain = healthy_avail < 2
        return {
            "raw_probs": raw_probs,
            "probs": cal_probs,
            "weights": weights,
            "confidence": np.max(cal_probs, axis=-1),
            "uncertainty": np.clip(norm_entropy, 0.0, 1.0),
            "ood_distance": ood_dist,
            "abstain": abstain,
        }
