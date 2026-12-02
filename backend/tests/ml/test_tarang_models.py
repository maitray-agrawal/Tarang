"""Unit, invariant, and fold-isolation tests for TARANG models (A1-A4 & QA B1-B2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from ml.tarang_trainer import (
    TarangTrainConfig,
    _eval_ghost_fold,
    _prepare_noisy_tensors,
    _train_ghost_suite,
    _train_tarang_fold,
    predict_tarang_scenario,
)

from app.models.fusion.tarang_fusion import TarangFusionNet
from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor


def _toy_groups() -> dict[str, list[str]]:
    return {
        "vibration": ["v0", "v1"],
        "acoustic": ["a0", "a1"],
        "power": ["p0"],
        "context": [
            "ctx_spindle_rpm_mean",
            "ctx_spindle_rpm_std",
            "ctx_feed_mm_s_mean",
            "ctx_feed_mm_s_std",
        ],
    }


def test_fold_residualized_preprocessor_fit_strictly_on_train() -> None:
    """QA B2: Validation extreme values must never alter train fit or clean target transform."""
    rng = np.random.default_rng(7)
    groups = _toy_groups()
    tr_rows = []
    for rid, lbl, rpm in [("tr1", "normal", 3500.0), ("tr2", "abnormal", 9500.0)]:
        for _ in range(12):
            rv = rpm + float(rng.normal(0.0, 40.0))
            tr_rows.append(
                {
                    "window_id": f"{rid}_{len(tr_rows)}",
                    "run_id": rid,
                    "label": lbl,
                    "v0": float(0.001 * rv + rng.normal(0, 0.1)),
                    "v1": float(0.002 * rv + rng.normal(0, 0.1)),
                    "a0": float(0.003 * rv),
                    "a1": float(rng.normal(0, 1.0)),
                    "p0": float(0.5 * rv),
                    "ctx_spindle_rpm_mean": rv,
                    "ctx_spindle_rpm_std": 50.0,
                    "ctx_feed_mm_s_mean": 24.0,
                    "ctx_feed_mm_s_std": 1.0,
                }
            )
    df_tr = pd.DataFrame(tr_rows)
    df_va_clean = df_tr.iloc[[0]].copy()
    df_va_clean["run_id"] = "va_clean"
    df_va_outlier = pd.concat(
        [
            df_va_clean,
            pd.DataFrame(
                [
                    {
                        "window_id": f"out_{i}",
                        "run_id": "va_poison",
                        "label": "defective_tool",
                        "v0": 1e6,
                        "v1": 1e6,
                        "a0": 1e6,
                        "a1": 1e6,
                        "p0": 1e6,
                        "ctx_spindle_rpm_mean": 1e6,
                        "ctx_spindle_rpm_std": 1e6,
                        "ctx_feed_mm_s_mean": 1e6,
                        "ctx_feed_mm_s_std": 1e6,
                    }
                    for i in range(6)
                ]
            ),
        ],
        ignore_index=True,
    )
    prep = FoldResidualizedPreprocessor.fit(df_tr, groups, [])
    # Fit does not receive va rows at all; transform output on row 0 is invariant to extra rows
    t_clean = prep.transform(df_va_clean)
    t_out = prep.transform(df_va_outlier)
    for mod in PHYSICAL_MODALITIES:
        assert np.allclose(t_clean[mod][0], t_out[mod][0], atol=1e-7)
    # Dropping a modality zeros its transformed array cleanly
    t_drop = prep.transform(df_va_clean, drop_modalities=("vibration",))
    assert np.allclose(t_drop["vibration"], 0.0)


def test_tarang_weight_invariants_dropped_zero_and_noise_lowers_weight() -> None:
    """QA B1: Dropped modality gets weight=0 with rest summing to 1; noise lowers weight."""
    torch.manual_seed(11)
    net = TarangFusionNet(in_dims={"vibration": 4, "acoustic": 6, "power": 3}, emb_dim=16)
    net.eval()
    x = {
        "vibration": torch.randn(5, 4),
        "acoustic": torch.randn(5, 6),
        "power": torch.randn(5, 3),
    }

    # 1. Clean: weights sum to 1 across available physical modalities
    s_clean = torch.full((5, 3), 0.95)
    m_all = torch.ones((5, 3))
    out_clean = net(x, s_clean, m_all)
    w_clean = out_clean["weights"]
    assert torch.allclose(w_clean.sum(dim=-1), torch.ones(5), atol=1e-6)
    assert torch.allclose(out_clean["probs"].sum(dim=-1), torch.ones(5), atol=1e-6)

    # 2. Dropped vibration -> weight[0] == 0.0 and weight[1] + weight[2] == 1.0
    m_drop_vib = torch.tensor([[0.0, 1.0, 1.0]] * 5)
    s_drop_vib = torch.tensor([[0.0, 0.95, 0.95]] * 5)
    out_drop = net(x, s_drop_vib, m_drop_vib)
    w_drop = out_drop["weights"]
    assert torch.allclose(w_drop[:, 0], torch.zeros(5), atol=1e-7)
    assert torch.allclose(w_drop.sum(dim=-1), torch.ones(5), atol=1e-6)

    # 3. Noise on acoustic lowers acoustic reliability s_aco -> strictly lowers w_acoustic
    s_noisy_aco = torch.tensor([[0.95, 0.05, 0.95]] * 5)
    x_noisy = {**x, "acoustic": x["acoustic"] + 3.0 * torch.randn(5, 6)}
    out_noisy = net(x_noisy, s_noisy_aco, m_all)
    assert torch.all(out_noisy["weights"][:, 1] < w_clean[:, 1])


def test_tarang_trainer_and_ghost_channel_end_to_end() -> None:
    """Exercise fold training, E1-E4 scenario prediction, and Ghost reconstruction."""
    rng = np.random.default_rng(23)
    groups = _toy_groups()
    rows = []
    n_rows = []
    for rid, lbl, shift in [
        ("r1", "normal", 0.0),
        ("r2", "abnormal", 3.0),
        ("r3", "defective_tool", -3.0),
    ]:
        for k in range(12):
            wid = f"{rid}_w{k}"
            rows.append(
                {
                    "window_id": wid,
                    "run_id": rid,
                    "label": lbl,
                    "v0": float(shift + rng.normal(0, 0.2)),
                    "v1": float(shift + rng.normal(0, 0.2)),
                    "a0": float(shift + rng.normal(0, 0.2)),
                    "a1": float(shift + rng.normal(0, 0.2)),
                    "p0": float(shift + rng.normal(0, 0.2)),
                    "ctx_spindle_rpm_mean": 8000.0,
                    "ctx_spindle_rpm_std": 20.0,
                    "ctx_feed_mm_s_mean": 25.0,
                    "ctx_feed_mm_s_std": 0.5,
                }
            )
            n_rows.append(
                {
                    "window_id": wid,
                    "run_id": rid,
                    "s_vib_clean": 0.92,
                    "s_aco_clean": 0.94,
                    "s_pwr_clean": 0.90,
                    "s_vib_noise": 0.06,
                    "s_aco_noise": 0.04,
                    "s_pwr_noise": 0.09,
                    "noise__v0": float(rng.normal(0, 4.0)),
                    "noise__v1": float(rng.normal(0, 4.0)),
                    "noise__a0": float(rng.normal(0, 4.0)),
                    "noise__a1": float(rng.normal(0, 4.0)),
                    "noise__p0": float(rng.normal(0, 4.0)),
                }
            )
    df = pd.DataFrame(rows)
    noise_df = pd.DataFrame(n_rows)
    prep = FoldResidualizedPreprocessor.fit(df, groups, [])
    xc, xn, sd = _prepare_noisy_tensors(df, noise_df, prep, groups)
    cfg = TarangTrainConfig(emb_dim=16, max_epochs=8, patience=4)
    model = _train_tarang_fold(
        x_tr_clean=xc,
        x_tr_noise=xn,
        s_tr=sd,
        y_tr=df["label"].to_numpy(dtype=object),
        groups=groups,
        cfg=cfg,
        seed=42,
    )
    for sc, drop_col in [("E1", None), ("E2", 0), ("E3", None), ("E4", 2)]:
        probs, w = predict_tarang_scenario(model, x_clean=xc, x_noise=xn, s_dict=sd, scenario=sc)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5)
        if drop_col is not None:
            assert np.allclose(w[:, drop_col], 0.0, atol=1e-6)

    # Ghost Channel fit/eval check
    norm_idx = np.where(df["label"].to_numpy() == "normal")[0]
    with torch.no_grad():
        emb = model.encoders({m: torch.from_numpy(xc[m][norm_idx]) for m in PHYSICAL_MODALITIES})
    ghost = _train_ghost_suite(emb, emb_dim=16, seed=42, epochs=20)
    ev = _eval_ghost_fold(
        ghost=ghost,
        emb_tr=emb,
        emb_va=emb,
        va_rids=df["run_id"].iloc[norm_idx].tolist(),
        fold_id=0,
        seed=42,
    )
    assert len(ev["per_modality_rows"]) == 3
    assert all("ghost_mse" in r and "mean_baseline_mse" in r for r in ev["per_modality_rows"])
