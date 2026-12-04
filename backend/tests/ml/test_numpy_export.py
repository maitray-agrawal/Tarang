"""Verify pure-NumPy export parity (<= 1e-5 vs torch), zero torch import, and DEFECT-10."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from ml.promote import promote_model_bundle

from app.models.fusion.numpy_runtime import NumpyTarangEnsemble
from app.sensor_intelligence.signal_dna import SignalDNAModel

REPO_ROOT = Path(__file__).resolve().parents[3]
DRY_RUN_DIR = REPO_ROOT / "artifacts" / "promote_dry_run" / "v0.1.0"


def test_numpy_runtime_module_imports_without_torch() -> None:
    backend_dir = str(REPO_ROOT / "backend")
    code = (
        "import sys; sys.path.insert(0, "
        + repr(backend_dir)
        + "); from app.models.fusion.numpy_runtime import NumpyTarangEnsemble; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_promote_dry_run_export_and_torch_parity_within_1e_5(tmp_path: Path) -> None:
    # Exercise both local DEV cache and CI-compatible clean-clone demo fallback (missing data_dir)
    summary_ci = promote_model_bundle(
        version="v0.1.0",
        dry_run=True,
        data_dir=tmp_path / "nonexistent_data_dir",
    )
    assert summary_ci["input_source"] == "demo_fallback"
    assert summary_ci["parity_max_abs_diff"]["raw_probs"] <= 1e-5
    assert summary_ci["parity_max_abs_diff"]["weights"] <= 1e-5
    assert summary_ci["parity_max_abs_diff"]["preprocessor"] <= 1e-5

    summary = promote_model_bundle(version="v0.1.0", dry_run=True)
    assert summary["dry_run"] is True
    assert summary["total_bytes"] < 25 * 1024 * 1024
    assert summary["parity_max_abs_diff"]["raw_probs"] <= 1e-5
    assert summary["parity_max_abs_diff"]["weights"] <= 1e-5
    assert summary["parity_max_abs_diff"]["preprocessor"] <= 1e-5

    assert (DRY_RUN_DIR / "weights.npz").exists()
    assert (DRY_RUN_DIR / "preprocessing.npz").exists()
    assert (DRY_RUN_DIR / "ood_stats.npz").exists()
    assert (DRY_RUN_DIR / "config.json").exists()

    ens = NumpyTarangEnsemble.load(DRY_RUN_DIR)
    # Edge check: extreme/NaN inputs never crash and abstain safely
    n = 2
    x_bad = {
        "vibration": np.full((n, ens.ood_dims["vibration"]), np.nan, dtype=np.float32),
        "acoustic": np.full((n, ens.ood_dims["acoustic"]), 1e9, dtype=np.float32),
        "power": np.zeros((n, ens.ood_dims["power"]), dtype=np.float32),
    }
    out = ens.predict_tensors(
        x_bad,
        np.array([[0.9, 0.9, 0.0], [0.9, 0.9, 0.0]], dtype=np.float32),
        np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32),
    )
    assert np.all(np.isfinite(out["probs"]))
    assert np.all(out["abstain"])


def test_signal_dna_defect_10_single_thread_inference() -> None:
    dna = SignalDNAModel.load(REPO_ROOT / "backend" / "model_store" / "signal_dna.joblib")
    for clf in dna.clf_by_mod.values():
        if hasattr(clf, "n_jobs"):
            assert clf.n_jobs == 1
    out = dna.predict_one("acoustic", np.zeros(32, dtype=np.float64))
    assert 0.0 <= out["reliability"] <= 1.0
    assert torch is not None  # keep torch imported cleanly in test process
