"""D4-ML-A Addendum tests: monotonicity, permutation, batching, robustness, shuffle, LORO, ECE."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ml.diagnostics.core import _safe_balanced_accuracy
from ml.fault_injector import POWER_FAULT_TYPES, corrupt_1d_array
from ml.tarang_trainer import (
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    predict_tarang_scenario,
)
from scipy.stats import spearmanr

from app.models.fusion.tarang_fusion import TarangFusionNet
from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor
from app.schemas import Availability, FailureType
from app.sensor_intelligence.signal_dna import SignalDNAHealthProvider, SignalDNAModel

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_addendum_1_signal_dna_monotonicity_all_fault_types_and_modalities() -> None:
    """1. Mean Signal DNA reliability decreases with severity (Spearman <= -0.3) per fault/mod."""
    dna = SignalDNAModel.load(REPO_ROOT / "backend" / "model_store" / "signal_dna.joblib")
    sig_df = pd.read_parquet(
        REPO_ROOT / "backend" / "demo_data" / "signal_store_imi_vm20i.parquet"
    )
    feat_df = pd.read_parquet(
        REPO_ROOT / "backend" / "demo_data" / "features_imi_vm20i.parquet"
    )
    merged = sig_df.merge(
        feat_df[["window_id", "pwr_sample_count", "pwr_gap_ratio"]],
        on="window_id",
        how="left",
    )
    rows = merged.iloc[::5].head(24)
    sevs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rng = np.random.default_rng(7)
    specs = [
        (
            "vibration",
            "vibration_json",
            [
                FailureType.DROPOUT,
                FailureType.INTERMITTENT,
                FailureType.NOISE,
                FailureType.DRIFT,
                FailureType.FLATLINE,
                FailureType.SATURATION,
                FailureType.STALE,
            ],
        ),
        (
            "acoustic",
            "acoustic_json",
            [
                FailureType.DROPOUT,
                FailureType.INTERMITTENT,
                FailureType.NOISE,
                FailureType.DRIFT,
                FailureType.FLATLINE,
                FailureType.SATURATION,
                FailureType.STALE,
            ],
        ),
        ("power", "power_json", list(POWER_FAULT_TYPES)),
    ]

    for mod, col, ftypes in specs:
        for ft in ftypes:
            sev_means: list[float] = []
            for s in sevs:
                rels: list[float] = []
                for r in rows.itertuples():
                    arr = np.asarray(json.loads(getattr(r, col)), dtype=np.float64)
                    if s == 0.0:
                        meta = (
                            {
                                "pwr_sample_count": float(r.pwr_sample_count),
                                "pwr_gap_ratio": float(r.pwr_gap_ratio),
                            }
                            if mod == "power"
                            else None
                        )
                        pred = dna.predict_one(mod, arr, meta=meta)
                    elif mod == "power" and ft == FailureType.STALE:
                        pred = dna.predict_one(
                            mod,
                            np.array([]),
                            meta={
                                "is_injected_fault": True,
                                "natural_mtc_gap": False,
                                "pwr_sample_count": 0.0 if s >= 0.4 else 1.0,
                                "pwr_gap_ratio": min(1.0, 0.5 + 0.5 * s),
                                "pwr_time_since_last_sample_s": 1.0 + 4.0 * s,
                            },
                        )
                    else:
                        corr, mr = corrupt_1d_array(arr, fault_type=ft, severity=s, rng=rng)
                        meta = {"is_injected_fault": True, "injected_missing_ratio": float(mr)}
                        if mod == "power":
                            sc = (
                                0.0
                                if ft == FailureType.DROPOUT
                                else max(
                                    0.0,
                                    float(r.pwr_sample_count)
                                    * (1.0 - (s if ft == FailureType.INTERMITTENT else 0.0)),
                                )
                            )
                            meta["pwr_sample_count"] = sc
                            meta["pwr_gap_ratio"] = 1.0 if sc == 0 else max(0.0, 1.0 - sc / 6.86)
                        pred = dna.predict_one(mod, corr, meta=meta)
                    rels.append(float(pred["reliability"]))
                sev_means.append(float(np.mean(rels)))
            rho, _ = spearmanr(sevs, sev_means)
            assert rho <= -0.3, f"Non-monotonic {mod}/{ft.value}: rho={rho:.4f}, means={sev_means}"


def test_addendum_2_weight_invariants_and_modality_order_permutation() -> None:
    """2. Weights >=0, sum=1 on available, drop=0, and modality-order permutation invariance."""
    torch.manual_seed(31)
    net = TarangFusionNet(in_dims={"vibration": 5, "acoustic": 7, "power": 3}, emb_dim=16)
    net.eval()
    x_base = {
        "vibration": torch.randn(4, 5),
        "acoustic": torch.randn(4, 7),
        "power": torch.randn(4, 3),
    }
    rel = torch.tensor([[0.9, 0.4, 0.7]] * 4)
    avail = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])

    with torch.no_grad():
        ref_out = net(x_base, rel, avail)
        w_ref = ref_out["weights"]
        assert torch.all(w_ref >= 0.0)
        assert torch.allclose(w_ref.sum(dim=-1), torch.ones(4), atol=1e-6)
        assert float(w_ref[0, 1]) == 0.0
        assert float(w_ref[2, 0]) == 0.0
        assert float(w_ref[3, 2]) == 0.0

        # Permuting dict insertion order of x_by_mod yields identical prediction and weights
        for perm in itertools.permutations(PHYSICAL_MODALITIES):
            x_perm = {m: x_base[m] for m in perm}
            p_out = net(x_perm, rel, avail)
            assert torch.allclose(p_out["probs"], ref_out["probs"], atol=1e-6)
            assert torch.allclose(p_out["weights"], ref_out["weights"], atol=1e-6)

        # Permuting fusion slot order permutes weights identically & keeps z / probs invariant
        emb_dict = net.encoders(x_base)
        emb_ref = [emb_dict[m] for m in PHYSICAL_MODALITIES]
        z_ref, w_f_ref = net.fusion(emb_ref, rel, avail)
        p_f_ref, _, _ = net.head(z_ref)
        for p_idx in itertools.permutations(range(len(PHYSICAL_MODALITIES))):
            idx_t = list(p_idx)
            emb_p = [emb_ref[i] for i in idx_t]
            z_p, w_f_p = net.fusion(emb_p, rel[:, idx_t], avail[:, idx_t])
            p_f_p, _, _ = net.head(z_p)
            assert torch.allclose(w_f_p, w_f_ref[:, idx_t], atol=1e-6)
            assert torch.allclose(z_p, z_ref, atol=1e-6)
            assert torch.allclose(p_f_p, p_f_ref, atol=1e-6)


def test_addendum_3_determinism_and_single_vs_batch_parity() -> None:
    """3. Determinism with same seed + single vs batch inference agreement within 1e-6."""
    dna = SignalDNAModel.load(REPO_ROOT / "backend" / "model_store" / "signal_dna.joblib")
    rng = np.random.default_rng(101)
    sigs = [rng.normal(0.0, 1.0 + 0.2 * i, size=32) for i in range(6)]
    singles = [dna.predict_one("vibration", s) for s in sigs]
    batched = dna.predict_batch([("vibration", s, None) for s in sigs])
    for s_res, b_res in zip(singles, batched, strict=True):
        assert s_res["failure_type"] == b_res["failure_type"]
        assert abs(s_res["reliability"] - b_res["reliability"]) <= 1e-6

    # Fusion model: identical weights under same seed, plus N=1 vs N=6 parity <= 1e-6
    torch.manual_seed(77)
    n1 = TarangFusionNet(in_dims={"vibration": 4, "acoustic": 6, "power": 3}, emb_dim=16)
    torch.manual_seed(77)
    n2 = TarangFusionNet(in_dims={"vibration": 4, "acoustic": 6, "power": 3}, emb_dim=16)
    n1.eval()
    n2.eval()
    x_batch = {
        "vibration": torch.randn(6, 4),
        "acoustic": torch.randn(6, 6),
        "power": torch.randn(6, 3),
    }
    rel_b = torch.full((6, 3), 0.85)
    av_b = torch.ones((6, 3))
    out_b1 = n1(x_batch, rel_b, av_b)
    out_b2 = n2(x_batch, rel_b, av_b)
    assert torch.allclose(out_b1["probs"], out_b2["probs"], atol=0.0)
    for row in range(6):
        x_one = {k: v[row : row + 1] for k, v in x_batch.items()}
        out_one = n1(x_one, rel_b[row : row + 1], av_b[row : row + 1])
        assert torch.allclose(out_one["probs"][0], out_b1["probs"][row], atol=1e-6)
        assert torch.allclose(out_one["weights"][0], out_b1["weights"][row], atol=1e-6)


def test_addendum_4_robustness_nan_inf_empty_constant_extreme() -> None:
    """4. NaN, inf, empty, constant, extreme windows never crash or emit confident class."""
    dna = SignalDNAModel.load(REPO_ROOT / "backend" / "model_store" / "signal_dna.joblib")
    hp = SignalDNAHealthProvider(dna)

    # SignalDNAHealthProvider paths
    for label, arr in [
        ("nan", np.full(32, np.nan)),
        ("inf", np.full(32, np.inf)),
        ("neg_inf", np.full(32, -np.inf)),
        ("empty", np.array([])),
    ]:
        statuses = hp.evaluate(signals={"vibration": arr, "acoustic": arr, "power": arr})
        for st in statuses[:3]:
            assert st.availability == Availability.MISSING, (label, st)
            assert st.reliability == 0.0, (label, st)

    for label, arr in [
        ("constant", np.full(32, 5.0)),
        ("extreme_1e12", np.full(32, 1e12)),
    ]:
        statuses = hp.evaluate(signals={"vibration": arr, "acoustic": arr, "power": arr})
        for st in statuses[:3]:
            assert st.availability in (Availability.MISSING, Availability.DEGRADED), (label, st)
            assert st.reliability <= 0.05, (label, st)

    # TarangFusionNet tensor robustness: NaN, +Inf, -Inf, zeros/empty-signal stand-in, 1e12
    net = TarangFusionNet(in_dims={"vibration": 4, "acoustic": 4, "power": 4}, emb_dim=16)
    net.eval()
    av_all = torch.ones((5, 3))
    rel_all = torch.ones((5, 3))
    bad_rows = np.array(
        [
            [np.nan, np.nan, np.nan, np.nan],
            [np.inf, 1.0, 2.0, 3.0],
            [-np.inf, -np.inf, 0.0, 0.0],
            [1e12, -1e12, 1e12, 0.0],
            [0.0, 0.0, 0.0, 0.0],  # constant/empty stand-in paired w/ avail=0 or rel=0
        ],
        dtype=np.float32,
    )
    av_all[4, :] = 0.0  # empty/missing window
    x_bad = {m: torch.from_numpy(bad_rows.copy()) for m in PHYSICAL_MODALITIES}
    out = net(x_bad, rel_all, av_all)
    assert torch.isfinite(out["probs"]).all()
    assert torch.isfinite(out["weights"]).all()
    assert bool(torch.all(out["abstain"]).item()) is True
    # Every corrupted/all-missing row has uniform [1/3, 1/3, 1/3] max prob <= 0.34 (never confident)
    assert torch.all(out["probs"].max(dim=-1).values < 0.35)


def test_addendum_5_label_shuffle_sanity_synthetic_and_dev() -> None:
    """5. Label-shuffled training scores near random null (~0.33); real learnable differs."""
    rng = np.random.default_rng(13)
    groups = {
        "vibration": ["v0", "v1"],
        "acoustic": ["a0", "a1"],
        "power": ["p0"],
        "context": ["ctx_spindle_rpm_mean", "ctx_feed_mm_s_mean"],
    }
    rows, n_rows = [], []
    runs = [
        ("r1", "normal", 0.0),
        ("r2", "abnormal", 4.0),
        ("r3", "defective_tool", -4.0),
        ("r4", "normal", 0.0),
        ("r5", "abnormal", 4.0),
        ("r6", "defective_tool", -4.0),
    ]
    for rid, lbl, shift in runs:
        for k in range(12):
            wid = f"{rid}_{k}"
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
                    "ctx_spindle_rpm_mean": 7000.0,
                    "ctx_feed_mm_s_mean": 25.0,
                }
            )
            n_rows.append(
                {
                    "window_id": wid,
                    "run_id": rid,
                    "s_vib_clean": 0.95,
                    "s_aco_clean": 0.95,
                    "s_pwr_clean": 0.95,
                    "s_vib_noise": 0.05,
                    "s_aco_noise": 0.05,
                    "s_pwr_noise": 0.05,
                    "noise__v0": float(rng.normal(0, 3.0)),
                    "noise__v1": float(rng.normal(0, 3.0)),
                    "noise__a0": float(rng.normal(0, 3.0)),
                    "noise__a1": float(rng.normal(0, 3.0)),
                    "noise__p0": float(rng.normal(0, 3.0)),
                }
            )
    df = pd.DataFrame(rows)
    noise_df = pd.DataFrame(n_rows)
    folds = [
        {"train_runs": ["r1", "r2", "r3"], "val_runs": ["r4", "r5", "r6"]},
        {"train_runs": ["r4", "r5", "r6"], "val_runs": ["r1", "r2", "r3"]},
    ]
    cfg = TarangTrainConfig(emb_dim=16, max_epochs=60, patience=15, lr=5e-3, batch_size=16)

    def _run_cv(shuffle_seed: int | None) -> float:
        ys, ps = [], []
        for f in folds:
            tr = df[df["run_id"].isin(f["train_runs"])].reset_index(drop=True)
            va = df[df["run_id"].isin(f["val_runs"])].reset_index(drop=True)
            prep = FoldResidualizedPreprocessor.fit(tr, groups, [])
            xtr_c, xtr_n, s_tr = _prepare_noisy_tensors(tr, noise_df, prep, groups)
            xva_c, xva_n, s_va = _prepare_noisy_tensors(va, noise_df, prep, groups)
            y_tr = tr["label"].to_numpy(dtype=object).copy()
            if shuffle_seed is not None:
                np.random.default_rng(shuffle_seed).shuffle(y_tr)
            mdl = _train_tarang_fold(
                x_tr_clean=xtr_c,
                x_tr_noise=xtr_n,
                s_tr=s_tr,
                y_tr=y_tr,
                groups=groups,
                cfg=cfg,
                seed=42,
            )
            pr, _ = predict_tarang_scenario(
                mdl, x_clean=xva_c, x_noise=xva_n, s_dict=s_va, scenario="E1"
            )
            lbls = ["normal", "abnormal", "defective_tool"]
            ys.extend(va["label"].tolist())
            ps.extend(lbls[int(i)] for i in np.argmax(pr, axis=1))
        return _safe_balanced_accuracy(ys, ps)

    real_ba = _run_cv(None)
    shuf_ba = _run_cv(999)
    assert real_ba > 0.85
    assert shuf_ba <= 0.45
    assert (real_ba - shuf_ba) > 0.40

    # Also verify recorded DEV audit numbers exist and satisfy E2 clear real-vs-shuffled gap
    audit = json.loads(
        (REPO_ROOT / "ml" / "results" / "d4_ml_addendum_audit.json").read_text(encoding="utf-8")
    )
    e2 = audit["check_5_label_shuffle_sanity"]["E2"]
    assert e2["real_bal_acc"] > e2["shuffled_bal_acc"] + 0.10
    assert e2["shuffled_at_or_below_uniform_null"] is True


def test_addendum_6_and_7_loro_fragility_and_shift_ece_recorded() -> None:
    """6 & 7. Leave-one-run-out fragility flag (>0.10) & worst held-out run ECE recorded."""
    audit_path = REPO_ROOT / "ml" / "results" / "d4_ml_addendum_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    c67 = audit["check_6_and_7_loro_fragility_and_ece"]
    assert c67["any_fragile_gt_0_10"] is True
    assert any(
        r["run_id"] == "dataset1" and r["scenario"] == "E2"
        for r in c67["flagged_fragile_runs_gt_0_10"]
    )
    for sc in ("E1", "E2", "E3", "E4"):
        blk = c67["by_scenario"][sc]
        assert len(blk["loro_influence"]) == 9
        assert blk["worst_held_out_run"]["ece"] > blk["pooled_ece_15bin"]
