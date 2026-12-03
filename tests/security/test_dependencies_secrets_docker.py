from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"

SECRET_PATTERNS = (
    ("HuggingFace Token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("GitHub Token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("DB Credential URI", re.compile(r"(?:postgres|postgresql|mysql)://[^/\s:@]+:[^@\s]+@")),
)


def test_pip_audit_runtime_and_bandit_and_npm_audit_clean() -> None:
    """Confirm pinned runtime dependencies, frontend npm packages, and backend SAST pass."""
    # 1. pip-audit on runtime requirements
    audit_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_audit",
            "-r",
            str(BACKEND_DIR / "requirements-runtime.txt"),
            "--desc",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert audit_res.returncode == 0, f"pip-audit failed:\n{audit_res.stdout}\n{audit_res.stderr}"

    # 2. bandit medium/high SAST on backend/app
    bandit_res = subprocess.run(
        [sys.executable, "-m", "bandit", "-r", str(BACKEND_DIR / "app"), "-ll", "-q"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bandit_res.returncode == 0, (
        f"Bandit found Medium/High issues:\n{bandit_res.stdout}\n{bandit_res.stderr}"
    )

    # 3. npm audit clean check
    npm_log = REPO_ROOT / "artifacts" / "logs" / "npm_audit.json"
    if not npm_log.exists():
        npm_res = subprocess.run(
            ["npm", "audit", "--json"],
            cwd=str(FRONTEND_DIR),
            capture_output=True,
            text=True,
            check=False,
            shell=True,
        )
        data = json.loads(npm_res.stdout)
    else:
        raw_bytes = npm_log.read_bytes()
        raw_txt = (
            raw_bytes.decode("utf-16")
            if raw_bytes.startswith(b"\xff\xfe")
            else raw_bytes.decode("utf-8")
        )
        data = json.loads(raw_txt)
    assert data["metadata"]["vulnerabilities"]["total"] == 0


def test_git_full_history_secret_scan() -> None:
    """Scan all git commits (diff + added lines) for accidental secret leaks."""
    git_res = subprocess.run(
        ["git", "log", "-p", "--all", "--no-color"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        check=True,
    )
    leaks: list[str] = []
    for line in git_res.stdout.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        # Ignore documented RFC 2606 mock test URIs used in error-sanitization tests
        if "@db.example/" in line:
            continue
        for label, pat in SECRET_PATTERNS:
            if pat.search(line):
                leaks.append(f"{label}: {line[:120]}")
    assert leaks == [], f"Potential secret found in git history: {leaks[:5]}"


def test_dockerfiles_non_root_minimal_and_no_secrets() -> None:
    """Review backend/Dockerfile and deploy/hf/Dockerfile for non-root, cache-free, secret-free setup."""
    for rel in ("backend/Dockerfile", "deploy/hf/Dockerfile"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "FROM python:3.11-slim" in text
        assert re.search(r"^USER\s+(?:1000|tarang)\b", text, flags=re.MULTILINE), (
            f"{rel} missing non-root USER"
        )
        assert "--no-cache-dir" in text, f"{rel} should pass --no-cache-dir to pip install"
        assert "HEALTHCHECK" in text, f"{rel} missing HEALTHCHECK"
        assert "ADD http" not in text
        for forbidden in ("HF_TOKEN=", "VERCEL_TOKEN=", "PASSWORD=", "SECRET="):
            assert forbidden not in text, f"{rel} must not bake {forbidden}"
