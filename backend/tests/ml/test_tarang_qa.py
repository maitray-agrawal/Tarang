"""QA verification tests (B1, B4 hygiene, Ghost reporting, Signal DNA power FPR)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from app.models.fusion.tarang_fusion import TarangFusionNet
from app.models.preprocessing import PHYSICAL_MODALITIES

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_qa_fusion_invariants_each_modality_drop_and_noise() -> None:
    """QA B1: For any dropped modality w_m=0 and remaining sum=1; degrading s_m lowers w_m."""
    torch.manual_seed(17)
    net = TarangFusionNet(in_dims={"vibration": 6, "acoustic": 5, "power": 4}, emb_dim=16)
    net.eval()
    x = {
        "vibration": torch.randn(4, 6),
        "acoustic": torch.randn(4, 5),
        "power": torch.randn(4, 4),
    }
    s_clean = torch.full((4, 3), 0.95)
    m_all = torch.ones((4, 3))
    base_w = net(x, s_clean, m_all)["weights"]
    assert torch.allclose(base_w.sum(dim=-1), torch.ones(4), atol=1e-6)

    for drop_idx in range(3):
        avail = torch.ones((4, 3))
        avail[:, drop_idx] = 0.0
        s_drop = s_clean.clone()
        s_drop[:, drop_idx] = 0.0
        w_drop = net(x, s_drop, avail)["weights"]
        assert torch.allclose(w_drop[:, drop_idx], torch.zeros(4), atol=1e-7)
        assert torch.allclose(w_drop.sum(dim=-1), torch.ones(4), atol=1e-6)

        s_noisy = s_clean.clone()
        s_noisy[:, drop_idx] = 0.05
        w_noisy = net(x, s_noisy, m_all)["weights"]
        assert torch.all(w_noisy[:, drop_idx] < base_w[:, drop_idx])


def test_qa_no_dataset4_or_dataset5_in_training_or_tuning_paths() -> None:
    """QA B4: Ensure dataset4/dataset5 appear only in explicit exclusion lists."""
    allow_patterns = (
        "excluded_test_runs",
        "bad_runs =",
        "if run_id not in dev_pool or run_id in",
        "never read",
    )
    roots = [
        REPO_ROOT / "ml",
        REPO_ROOT / "backend" / "app" / "models",
        REPO_ROOT / "backend" / "app" / "sensor_intelligence",
    ]
    pat = re.compile(r"dataset[45]|ds[45]", re.I)
    violations: list[str] = []
    for root in roots:
        for py in sorted(root.rglob("*.py")):
            rel = py.relative_to(REPO_ROOT).as_posix()
            for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line) and not any(tok in line for tok in allow_patterns):
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, f"Unexpected dataset4/5 references: {violations}"


def test_qa_results_contracts_and_ghost_honest_reporting() -> None:
    """QA B1/B5: Verify tracked DEV results JSONs satisfy reporting & Ghost flag rules."""
    ghost_path = REPO_ROOT / "ml" / "results" / "ghost_channel_dev.json"
    eval_path = REPO_ROOT / "ml" / "results" / "tarang_e1_e4_dev.json"
    dna_path = REPO_ROOT / "ml" / "results" / "signal_dna_repaired.json"
    assert ghost_path.exists() and eval_path.exists() and dna_path.exists()

    ghost = json.loads(ghost_path.read_text(encoding="utf-8"))
    if not ghost["beats_mean_baseline_all_modalities"]:
        assert "HONEST NEGATIVE FLAG" in ghost["flag_note"]
        assert any(
            not ghost["by_modality"][m]["beats_mean_mse"]
            or not ghost["by_modality"][m]["beats_mean_cosine"]
            for m in PHYSICAL_MODALITIES
        )

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_data["dev_runs_only"] is True
    assert eval_data["excluded_test_runs"] == ["dataset4", "dataset5"]
    assert eval_data["seeds"] == [42, 43, 44, 45, 46]
    for sc in ("E1", "E2", "E3", "E4"):
        tarang = eval_data["scenarios"][sc]["TARANG"]
        assert "pooled_oof_balanced_accuracy" in tarang
        assert "pooled_oof_macro_f1" in tarang
        assert "run_cluster_bootstrap" in tarang
        assert "paired_vs_B4" in tarang

    dna = json.loads(dna_path.read_text(encoding="utf-8"))
    for domain in ("raw", "replay_32pt"):
        cfa = dna[domain]["clean_window_false_alarm"]
        assert cfa["false_alarm_rate"] <= 0.05
        assert cfa["per_modality"]["power"]["false_alarm_rate"] <= 0.05
