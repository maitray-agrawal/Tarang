"""DEV-only spindle-order spectral normalization experiment (adopted only if BalAcc CI > uniform)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ml.baselines import load_dev_inputs
from ml.diagnostics.core import uniform_random_baseline_oof
from ml.tarang_trainer import (
    TarangTrainConfig,
    _eval_tarang_cv,
    prepare_dev_cached_corruptions,
)

SPECTRAL_SUFFIXES: tuple[str, ...] = (
    "_spec_centroid_hz",
    "_spec_bandwidth_hz",
    "_spec_rolloff85_hz",
    "_dom_freq_hz",
)


def append_spindle_order_features(
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    groups: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Append dimensionless f / f_rot order features for vibration & acoustic spectral cols."""
    out_dev = dev_df.copy()
    out_noise = noise_df.copy()
    new_groups = {k: list(v) for k, v in groups.items()}

    f_rot_dev = np.maximum(1.0, out_dev["ctx_spindle_rpm_mean"].to_numpy(dtype=np.float64) / 60.0)
    # Match noise_df rows cleanly to dev_df f_rot by window_id
    f_rot_map = dict(zip(out_dev["window_id"].astype(str), f_rot_dev, strict=True))
    f_rot_noise = np.array(
        [f_rot_map.get(str(w), 1.0) for w in out_noise["window_id"]], dtype=np.float64
    )

    for mod in ("vibration", "acoustic"):
        added: list[str] = []
        for col in groups[mod]:
            if any(col.endswith(sfx) for sfx in SPECTRAL_SUFFIXES):
                ord_col = f"{col}_spindle_order"
                out_dev[ord_col] = out_dev[col].to_numpy(dtype=np.float64) / f_rot_dev
                n_col = f"noise__{col}"
                if n_col in out_noise.columns:
                    out_noise[f"noise__{ord_col}"] = (
                        out_noise[n_col].to_numpy(dtype=np.float64) / f_rot_noise
                    )
                else:
                    out_noise[f"noise__{ord_col}"] = 0.0
                added.append(ord_col)
        new_groups[mod].extend(added)
    return out_dev, out_noise, new_groups


def run_spindle_order_experiment(
    *,
    data_dir: Path = REPO_ROOT / "data" / "processed",
    trust_json: Path = REPO_ROOT / "ml" / "results" / "trust_calibration_dev.json",
    output_json: Path = REPO_ROOT / "ml" / "results" / "spindle_order_dev.json",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    """Test whether spindle-order normalization moves DEV BalAcc CI strictly above uniform null."""
    trust_doc = json.loads(trust_json.read_text(encoding="utf-8"))
    wc = trust_doc["winning_config"]
    cfg = TarangTrainConfig(
        dropout_p=float(wc["dropout_p"]),
        emb_dim=int(wc["emb_dim"]),
        weight_decay=float(wc["weight_decay"]),
        lr=float(wc["lr"]),
        ridge_alpha=float(wc.get("ridge_alpha", 10.0)),
    )

    dev_df, splits, fg = load_dev_inputs(data_dir)
    bad_runs = set(dev_df["run_id"].astype(str)) & {"dataset4", "dataset5"}
    if bad_runs:
        raise ValueError(f"Refusing non-DEV runs: {bad_runs}")

    folds = splits["group_k_folds"]
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    noise_df = prepare_dev_cached_corruptions(data_dir=data_dir)

    aug_dev, aug_noise, aug_groups = append_spindle_order_features(dev_df, noise_df, groups)
    res = _eval_tarang_cv(
        dev_df=aug_dev,
        noise_df=aug_noise,
        folds=folds,
        groups=aug_groups,
        power_linked=power_linked,
        cfg=cfg,
        seeds=seeds,
        n_boot=1000,
        compute_ghost=False,
    )

    unif = uniform_random_baseline_oof(dev_df, folds, n_draws=1000, seed=59)
    unif_mean = float(unif["pooled_balanced_accuracy_mean"])
    unif_ci_lo = float(unif["pooled_balanced_accuracy_ci95_low"])
    unif_ci_hi = float(unif["pooled_balanced_accuracy_ci95_high"])

    e1_sc = res["scenarios"]["E1"]
    e1_ba = float(e1_sc["pooled_oof_balanced_accuracy"])
    e1_ci = e1_sc["run_cluster_bootstrap"]["balanced_accuracy"]
    excludes_uniform_null = bool(float(e1_ci["ci95_low"]) > unif_ci_hi)

    out = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dev_runs_only": True,
        "excluded_test_runs": ["dataset4", "dataset5"],
        "config_hash": cfg.config_hash(),
        "seeds": list(seeds),
        "added_feature_counts": {
            "vibration": len(aug_groups["vibration"]) - len(groups["vibration"]),
            "acoustic": len(aug_groups["acoustic"]) - len(groups["acoustic"]),
        },
        "uniform_random_null_bal_acc": {
            "mean": unif_mean,
            "ci95_low": unif_ci_lo,
            "ci95_high": unif_ci_hi,
        },
        "E1_clean_with_spindle_order": {
            "balanced_accuracy": e1_ba,
            "macro_f1": float(e1_sc["pooled_oof_macro_f1"]),
            "run_cluster_ci95_low": float(e1_ci["ci95_low"]),
            "run_cluster_ci95_high": float(e1_ci["ci95_high"]),
            "excludes_uniform_random_null": excludes_uniform_null,
        },
        "scenarios_bal_acc": {
            sc: res["scenarios"][sc]["pooled_oof_balanced_accuracy"]
            for sc in ("E1", "E2", "E3", "E4")
        },
        "adopted": excludes_uniform_null,
        "decision_note": (
            "ADOPTED: E1 BalAcc 95% run-cluster CI strictly exceeds uniform-random null CI."
            if excludes_uniform_null
            else (
                "NEGATIVE RESULT (NOT ADOPTED): E1 BalAcc 95% run-cluster CI "
                f"[{e1_ci['ci95_low']}, {e1_ci['ci95_high']}] overlaps uniform-random null "
                f"[{unif_ci_lo}, {unif_ci_hi}]."
            )
        ),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    rep = run_spindle_order_experiment()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
