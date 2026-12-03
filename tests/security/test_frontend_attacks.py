from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

FORBIDDEN_CODE_SINKS = (
    ("dangerouslySetInnerHTML", re.compile(r"dangerouslySetInnerHTML")),
    ("eval(", re.compile(r"\beval\s*\(")),
    ("new Function(", re.compile(r"new\s+Function\s*\(")),
    ("innerHTML =", re.compile(r"\.innerHTML\s*=")),
    ("document.write(", re.compile(r"document\.write\s*\(")),
    ("window.location=", re.compile(r"window\.location(?:\.href)?\s*=")),
)


def test_frontend_source_has_zero_xss_sinks_or_open_redirects() -> None:
    """Scan all frontend source files for unsafe DOM sinks, eval, or open redirects."""
    hits: list[str] = []
    for path in sorted(FRONTEND_SRC.rglob("*")):
        if not path.is_file() or path.suffix not in {".ts", ".tsx", ".js", ".jsx", ".html"}:
            continue
        if ".test." in path.name:
            continue
        text = path.read_text(encoding="utf-8")
        for label, pattern in FORBIDDEN_CODE_SINKS:
            if pattern.search(text):
                hits.append(f"{path.relative_to(REPO_ROOT)} matched {label}")
        if "localStorage" in text or "sessionStorage" in text:
            hits.append(f"{path.relative_to(REPO_ROOT)} uses localStorage/sessionStorage")
    assert hits == []


def test_frontend_prod_bundle_contains_no_fixtures_secrets_or_local_paths() -> None:
    """Verify production Vite bundle (built without VITE_USE_FIXTURES) ships zero dev fixtures or secrets."""
    assets_dir = FRONTEND_DIST / "assets"
    if not assets_dir.exists():
        subprocess.run(["npm", "run", "build"], cwd=str(REPO_ROOT / "frontend"), check=True)

    forbidden_bundle_tokens = (
        "buildSyntheticScenario",
        "buildDevFixtureScenario",
        "HF_TOKEN",
        "VERCEL_TOKEN",
        "DATABASE_URL",
        "D:\\Tarang",
        "C:\\Users",
    )
    js_files = list(assets_dir.glob("*.js"))
    assert js_files, "No built JS assets found under frontend/dist/assets"

    for js_file in js_files:
        content = js_file.read_text(encoding="utf-8", errors="ignore")
        for tok in forbidden_bundle_tokens:
            assert tok not in content, f"Bundle {js_file.name} leaked forbidden token {tok!r}"
