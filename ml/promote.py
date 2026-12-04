"""Export and promote pure-NumPy TARANG fusion ensemble (with torch parity gate)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.fusion.numpy_runtime import NumpyTarangEnsemble
from app.models.preprocessing import PHYSICAL_MODALITIES, FoldResidualizedPreprocessor

from ml.baselines import load_dev_inputs
from ml.calibration_trust import MahalanobisOODDetector
from ml.tarang_trainer import (
    DEFAULT_NOISE_CACHE,
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    prepare_dev_cached_corruptions,
)


def _load_promote_training_inputs(
    data_dir: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str], pd.DataFrame, str]:
    """Load full DEV inputs locally, or fall back to committed demo_data on clean CI clones."""
    feat_full = data_dir / "features_imi_vm20i.parquet"
    if feat_full.exists() and DEFAULT_NOISE_CACHE.exists():
        dev_df, _splits, fg = load_dev_inputs(data_dir)
        noise_df = prepare_dev_cached_corruptions(data_dir=data_dir)
        return (
            dev_df,
            fg["groups"],
            list(fg["power_linked_context_columns"]),
            noise_df,
            "full_dev",
        )

    demo_dir = BACKEND_DIR / "demo_data"
    demo_df = pd.read_parquet(demo_dir / "features_imi_vm20i.parquet")
    fg = json.loads((demo_dir / "feature_groups.json").read_text(encoding="utf-8"))
    groups = fg["groups"]
    power_linked = list(fg["power_linked_context_columns"])

    bank = pd.read_parquet(demo_dir / "fault_bank.parquet")
    b_aco = bank[(bank["preset"] == "noise_acoustic") & (bank["severity"] == 1.0)].set_index(
        "window_id"
    )
    b_vib = bank[(bank["preset"] == "drift_vibration") & (bank["severity"] == 1.0)].set_index(
        "window_id"
    )
    b_pwr = bank[(bank["preset"] == "intermittent_power") & (bank["severity"] == 1.0)].set_index(
        "window_id"
    )

    noise_rows: list[dict[str, Any]] = []
    for wid in demo_df["window_id"].astype(str):
        row_a = b_aco.loc[wid]
        row_v = b_vib.loc[wid]
        row_p = b_pwr.loc[wid]
        rec: dict[str, Any] = {
            "window_id": wid,
            "s_vib_clean": float(row_v["clean_target_reliability"]),
            "s_aco_clean": float(row_a["clean_target_reliability"]),
            "s_pwr_clean": float(row_p["clean_target_reliability"]),
            "s_vib_noise": float(row_v["sdna_vib_reliability"]),
            "s_aco_noise": float(row_a["sdna_aco_reliability"]),
            "s_pwr_noise": float(row_p["sdna_pwr_reliability"]),
        }
        for col in groups["vibration"]:
            rec[f"noise__{col}"] = float(row_v[col])
        for col in groups["acoustic"]:
            rec[f"noise__{col}"] = float(row_a[col])
        for col in groups["power"]:
            rec[f"noise__{col}"] = float(row_p[col])
        noise_rows.append(rec)

    return demo_df, groups, power_linked, pd.DataFrame(noise_rows), "demo_fallback"


def promote_model_bundle(
    *,
    version: str = "v0.1.0",
    dry_run: bool = False,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    trust_json: Path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json",
    search_json: Path = REPO_ROOT / "ml" / "results" / "search_summary.json",
    max_parity_diff: float = 1e-5,
) -> dict[str, Any]:
    """Train final promoted DEV config, export NumPy artifacts, and assert torch<=1e-5 parity."""
    trust_doc = json.loads(trust_json.read_text(encoding="utf-8"))
    search_doc = json.loads(search_json.read_text(encoding="utf-8"))
    wc = trust_doc["winning_config"]
    cfg = TarangTrainConfig(
        dropout_p=float(wc["dropout_p"]),
        emb_dim=int(wc["emb_dim"]),
        weight_decay=float(wc["weight_decay"]),
        lr=float(wc["lr"]),
        ridge_alpha=float(wc.get("ridge_alpha", 10.0)),
    )
    seeds = [int(s) for s in trust_doc["seeds"]]

    dev_df, groups, power_linked, noise_df, input_source = _load_promote_training_inputs(data_dir)
    bad_runs = set(dev_df["run_id"].astype(str)) & {"dataset4", "dataset5"}
    if bad_runs:
        raise ValueError(f"Refusing non-DEV runs in promote export: {bad_runs}")

    # Fit preprocessor + OOD + 5-seed ensemble strictly on DEV (train+val runs)
    prep = FoldResidualizedPreprocessor.fit(
        dev_df, groups, power_linked, ridge_alpha=cfg.ridge_alpha
    )
    x_dev_c, x_dev_n, s_dev = _prepare_noisy_tensors(dev_df, noise_df, prep, groups)
    ood = MahalanobisOODDetector.fit(x_dev_c, reg=1e-2)
    y_dev = dev_df["label"].to_numpy(dtype=object)

    torch_models = [
        _train_tarang_fold(
            x_tr_clean=x_dev_c,
            x_tr_noise=x_dev_n,
            s_tr=s_dev,
            y_tr=y_dev,
            groups=groups,
            cfg=cfg,
            seed=sd,
        )
        for sd in seeds
    ]

    bundle_root = (
        REPO_ROOT / "artifacts" / "promote_dry_run" if dry_run else BACKEND_DIR / "model_store"
    )
    bundle_dir = bundle_root / version
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Save weights.npz
    weight_dict: dict[str, np.ndarray] = {}
    for s_idx, mdl in enumerate(torch_models):
        mdl.eval()
        for pname, ptensor in mdl.state_dict().items():
            weight_dict[f"seed_{s_idx}__{pname}"] = ptensor.detach().cpu().numpy()
    np.savez_compressed(bundle_dir / "weights.npz", **weight_dict)

    # Save preprocessing.npz
    prep_dict: dict[str, np.ndarray] = {}
    if prep.ctx_scaler is not None:
        prep_dict["ctx_scaler_mean"] = np.asarray(prep.ctx_scaler.mean_, dtype=np.float64)
        prep_dict["ctx_scaler_scale"] = np.asarray(prep.ctx_scaler.scale_, dtype=np.float64)
    for mod in PHYSICAL_MODALITIES:
        if mod in prep.ridge_by_mod:
            prep_dict[f"ridge_coef_{mod}"] = np.asarray(prep.ridge_by_mod[mod].coef_, dtype=np.float64)
            prep_dict[f"ridge_intercept_{mod}"] = np.asarray(
                prep.ridge_by_mod[mod].intercept_, dtype=np.float64
            )
        prep_dict[f"mod_scaler_mean_{mod}"] = np.asarray(
            prep.scaler_by_mod[mod].mean_, dtype=np.float64
        )
        prep_dict[f"mod_scaler_scale_{mod}"] = np.asarray(
            prep.scaler_by_mod[mod].scale_, dtype=np.float64
        )
    np.savez_compressed(bundle_dir / "preprocessing.npz", **prep_dict)

    # Save ood_stats.npz
    ood_dict_save: dict[str, np.ndarray] = {}
    for mod in PHYSICAL_MODALITIES:
        ood_dict_save[f"mean_{mod}"] = np.asarray(ood.means[mod], dtype=np.float64)
        ood_dict_save[f"precision_{mod}"] = np.asarray(ood.precisions[mod], dtype=np.float64)
    np.savez_compressed(bundle_dir / "ood_stats.npz", **ood_dict_save)

    # Save config.json (hyperparams, thresholds, temperature, abstention policy, preprocessing meta)
    cfg_payload = {
        "version": version,
        "dry_run": bool(dry_run),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "trial_id": int(search_doc["winning_trial"]["trial_id"]),
        "config_hash": cfg.config_hash(),
        "winning_config": wc,
        "seeds": seeds,
        "deploy_temperature": float(trust_doc["deploy_temperature"]),
        "abstention_policy": trust_doc["abstention_policy"]["mode"],
        "adopted_rules": trust_doc["abstention_policy"]["adopted_rules"],
        "thresholds": trust_doc["abstention_policy"]["thresholds"],
        "preprocessing_meta": {
            "groups": {m: list(groups[m]) for m in PHYSICAL_MODALITIES},
            "ctx_cols": list(prep.ctx_cols),
            "power_linked_cols": list(prep.power_linked_cols),
        },
        "ood_reg": float(ood.reg),
    }
    (bundle_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    # Torch vs NumPy parity verification across clean, dropped, noisy, and single-row inputs
    np_ensemble = NumpyTarangEnsemble.load(bundle_dir)
    n_test = min(32, len(dev_df))
    x_sub = {m: x_dev_c[m][:n_test] for m in PHYSICAL_MODALITIES}
    rel_clean = s_dev["clean"][:n_test]
    avail_clean = np.ones((n_test, 3), dtype=np.float32)

    x_drop_vib = {**x_sub, "vibration": np.zeros_like(x_sub["vibration"])}
    rel_drop_vib = rel_clean.copy()
    rel_drop_vib[:, 0] = 0.0
    avail_drop_vib = avail_clean.copy()
    avail_drop_vib[:, 0] = 0.0

    max_diff_probs = 0.0
    max_diff_weights = 0.0
    for tag_x, tag_r, tag_a in (
        (x_sub, rel_clean, avail_clean),
        (x_drop_vib, rel_drop_vib, avail_drop_vib),
        ({m: x_sub[m][:1] for m in PHYSICAL_MODALITIES}, rel_clean[:1], avail_clean[:1]),
    ):
        with torch.no_grad():
            t_probs = []
            t_weights = []
            xt = {m: torch.from_numpy(tag_x[m]) for m in PHYSICAL_MODALITIES}
            rt = torch.from_numpy(tag_r)
            at = torch.from_numpy(tag_a)
            for mdl in torch_models:
                out_t = mdl(xt, rt, at)
                t_probs.append(out_t["probs"].numpy().astype(np.float64))
                t_weights.append(out_t["weights"].numpy().astype(np.float64))
            torch_raw = np.mean(t_probs, axis=0)
            torch_w = np.mean(t_weights, axis=0)

        np_out = np_ensemble.predict_tensors(tag_x, tag_r, tag_a)
        max_diff_probs = max(max_diff_probs, float(np.max(np.abs(torch_raw - np_out["raw_probs"]))))
        max_diff_weights = max(max_diff_weights, float(np.max(np.abs(torch_w - np_out["weights"]))))

    if max_diff_probs > max_parity_diff or max_diff_weights > max_parity_diff:
        raise RuntimeError(
            f"NumPy parity failed: probs diff={max_diff_probs}, weights diff={max_diff_weights}"
        )

    # Verify preprocessing parity vs FoldResidualizedPreprocessor
    sample_rows = dev_df.head(8).to_dict(orient="records")
    prep_np = np_ensemble.preprocessor.transform_feature_rows(sample_rows)
    prep_sk = prep.transform(dev_df.head(8))
    max_diff_prep = max(
        float(np.max(np.abs(prep_np[m] - prep_sk[m]))) for m in PHYSICAL_MODALITIES
    )
    if max_diff_prep > max_parity_diff:
        raise RuntimeError(f"Preprocessor parity failed: diff={max_diff_prep}")

    if not dry_run:
        (BACKEND_DIR / "model_store" / "current.txt").write_text(f"{version}\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    summary = {
        "version": version,
        "dry_run": bool(dry_run),
        "input_source": input_source,
        "bundle_dir": str(bundle_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 4),
        "config_hash": cfg.config_hash(),
        "parity_max_abs_diff": {
            "raw_probs": max_diff_probs,
            "weights": max_diff_weights,
            "preprocessor": max_diff_prep,
        },
        "weights_sha256": hashlib.sha256((bundle_dir / "weights.npz").read_bytes()).hexdigest(),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export pure-NumPy TARANG bundle.")
    parser.add_argument("--version", default="v0.1.0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rep = promote_model_bundle(version=args.version, dry_run=args.dry_run)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
