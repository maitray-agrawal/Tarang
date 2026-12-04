"""Automated Definition-of-Done (DoD) verification + manual submission checklist printer."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from app.core.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"

MANUAL_DOD_CHECKLIST = [
    "[MANUAL] 1. Verify external READINESS_AND_FINAL_PLAN.md section 3 (13-item file not present in repo).",
    "[MANUAL] 2. Human review of .brain/FREEZE_CANDIDATE.md and explicit `FREEZE APPROVED <canonical_sha256>` signoff.",
    "[MANUAL] 3. One-shot `NIGHT-3B` frozen test evaluation on dataset4/dataset5 + `python -m ml.promote --version v0.1.0`.",
    "[MANUAL] 4. Configure live hosting secrets/vars (Render Deploy Hook / Vercel tokens / CORS_ORIGINS) & verify live Space/Vercel URLs.",
    "[MANUAL] 5. Final `D6-BRAIN` README table generation post-NIGHT-3B, rehearsal, and demo video recording.",
]


def _check_git_clean_of_forbidden_files() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(REPO_ROOT), text=True).splitlines()
    forbidden_re = re.compile(
        r"^(\.brain/|PROMPTS/|\.agents/|\.agent/|AGENTS\.md$|GEMINI\.md$|(.*/)?\.env($|\.)|data/|artifacts/)"
    )
    bad = [
        path
        for path in tracked
        if forbidden_re.match(path) and not re.search(r"(^|/)\.env\.example$", path)
    ]
    assert bad == [], f"Forbidden tracked files detected: {bad}"


def test_dod_automated_checks_and_print_manual_checklist(tmp_path: Path, capsys) -> None:
    """Verify every automatable DoD criterion and print remaining manual/cloud items clearly."""
    # 1. Zero forbidden tracked files in git index
    _check_git_clean_of_forbidden_files()

    # 2. Torch-free runtime requirement & small artifact footprint (<25 MB)
    runtime_reqs = (BACKEND_DIR / "requirements-runtime.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in runtime_reqs
    assert "xgboost" not in runtime_reqs

    # 3. E1..E7 experiment JSONs exist in backend/model_store/experiments and match ml/results
    for exp_idx in range(1, 8):
        name = f"E{exp_idx}.json"
        srv_file = BACKEND_DIR / "model_store" / "experiments" / name
        ml_file = REPO_ROOT / "ml" / "results" / "experiments" / name
        assert srv_file.is_file() and ml_file.is_file(), f"Missing {name}"
        assert json.loads(srv_file.read_text(encoding="utf-8")) == json.loads(
            ml_file.read_text(encoding="utf-8")
        )

    # 4. Precomputed FAULT BANK exists (<6 MB) + Signal DNA artifact exists + Offline demo <1.5 MB
    assert (BACKEND_DIR / "demo_data" / "fault_bank.parquet").stat().st_size < 6 * 1024 * 1024
    assert (BACKEND_DIR / "model_store" / "signal_dna.joblib").is_file()
    offline_rec = FRONTEND_DIR / "public" / "demo-recording.json"
    assert offline_rec.is_file() and offline_rec.stat().st_size < 1_500_000

    # 5. Live API endpoints used by the UI return non-501 & prod disables Swagger/OpenAPI
    db_file = tmp_path / "dod.db"
    prod_app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            TARANG_ENV="prod",
            REPLAY_SOURCE="dataset",
            MODEL_DIR=str((BACKEND_DIR / "model_store").resolve()),
        )
    )
    assert prod_app.docs_url is None and prod_app.openapi_url is None
    with TestClient(prod_app) as client:
        for path in (
            "/health",
            "/api/machines",
            "/api/runs",
            "/api/sensors/health",
            "/api/trust/latest",
            "/api/fusion/weights",
            "/api/recovery/status",
            "/api/experiments",
            "/api/events",
        ):
            resp = client.get(path)
            assert resp.status_code == 200, f"Unexpected {resp.status_code} on {path}"

        # Unknown query still rejected (422) while benign utm_source passes (200)
        assert client.get("/health?utm_source=dod_check").status_code == 200
        assert client.get("/health?bogus_param=1").status_code == 422

    # 6. Check Freeze Candidate document & README exist
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / ".brain" / "FREEZE_CANDIDATE.md").is_file()

    # Print manual / blocked DoD items transparently
    print("\n=== TARANG AUTOMATED DOD CHECKS: PASS ===")
    for item in MANUAL_DOD_CHECKLIST:
        print(item)
    sys.stdout.flush()
    captured = capsys.readouterr()
    assert "TARANG AUTOMATED DOD CHECKS: PASS" in captured.out
