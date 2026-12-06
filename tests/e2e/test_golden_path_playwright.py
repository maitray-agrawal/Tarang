"""Golden-path headless Playwright E2E test for TARANG's 5-step D4 demo storyline.

Parametrised via environment variables so the same suite runs locally OR against live deployments:
  - TARANG_BACKEND_URL (e.g. https://tarang-api.onrender.com)
  - TARANG_FRONTEND_URL (e.g. https://tarang.vercel.app)
When unset, spawns a clean local FastAPI backend + Vite preview server on ephemeral ports.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
ARTIFACTS_UX_DIR = REPO_ROOT / "artifacts" / "ux"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _wait_http(url: str, timeout_s: float = 45.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=2.0) as resp:
                if resp.status < 500:
                    return
        except (OSError, TimeoutError, ValueError):
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


def _stop_proc(proc: subprocess.Popen[bytes] | subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _resolve_python() -> str:
    for candidate in (
        BACKEND_DIR / ".venv" / "Scripts" / "python.exe",
        BACKEND_DIR / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


@pytest.fixture(scope="module")
def target_urls() -> Iterator[tuple[str, str]]:
    """Yield `(backend_url, frontend_url)` from env vars or temporary local servers."""
    ext_backend = os.environ.get("TARANG_BACKEND_URL", "").strip().rstrip("/")
    ext_frontend = os.environ.get("TARANG_FRONTEND_URL", "").strip().rstrip("/")
    if ext_backend and ext_frontend:
        _wait_http(f"{ext_backend}/health", timeout_s=60.0)
        _wait_http(ext_frontend, timeout_s=30.0)
        yield ext_backend, ext_frontend
        return

    playwright = pytest.importorskip("playwright.sync_api")
    del playwright

    if not (FRONTEND_DIR / "node_modules").exists():
        pytest.skip("frontend/node_modules missing; run npm install first.")

    tmpdir = tempfile.mkdtemp(prefix="tarang-e2e-")
    be_port = _free_port()
    fe_port = _free_port()
    backend_url = f"http://127.0.0.1:{be_port}"
    frontend_url = f"http://localhost:{fe_port}"
    db_path = (Path(tmpdir) / "e2e.db").as_posix()
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    npx_cmd = "npx.cmd" if os.name == "nt" else "npx"

    be_log = (Path(tmpdir) / "backend.log").open("w", encoding="utf-8")
    fe_log = (Path(tmpdir) / "frontend.log").open("w", encoding="utf-8")
    be_proc: subprocess.Popen[str] | None = None
    fe_proc: subprocess.Popen[str] | None = None

    try:
        # Build production bundle targeting this ephemeral backend port without mocks.
        build_env = {**os.environ, "VITE_API_BASE_URL": backend_url}
        subprocess.run(
            [npm_cmd, "run", "build"],
            cwd=str(FRONTEND_DIR),
            env=build_env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )

        be_env = {
            **os.environ,
            "TARANG_ENV": "development",
            "REPLAY_SOURCE": "dataset",
            "DATABASE_URL": f"sqlite:///{db_path}",
            "CORS_ORIGINS": f"{frontend_url},http://127.0.0.1:{fe_port}",
        }
        be_proc = subprocess.Popen(
            [
                _resolve_python(),
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(be_port),
            ],
            cwd=str(BACKEND_DIR),
            env=be_env,
            stdout=be_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_http(f"{backend_url}/health", timeout_s=45.0)

        fe_proc = subprocess.Popen(
            [
                npx_cmd,
                "vite",
                "preview",
                "--host",
                "127.0.0.1",
                "--port",
                str(fe_port),
                "--strictPort",
            ],
            cwd=str(FRONTEND_DIR),
            stdout=fe_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_http(f"http://127.0.0.1:{fe_port}/", timeout_s=20.0)
        yield backend_url, frontend_url
    finally:
        _stop_proc(fe_proc)
        _stop_proc(be_proc)
        be_log.close()
        fe_log.close()
        shutil.rmtree(tmpdir, ignore_errors=True)
        # Restore default clean local production build without ephemeral port baked into dist.
        subprocess.run(
            [npm_cmd, "run", "build"],
            cwd=str(FRONTEND_DIR),
            env={k: v for k, v in os.environ.items() if k != "VITE_API_BASE_URL"},
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )


def test_golden_path_5_step_storyline_under_90s(target_urls: tuple[str, str]) -> None:
    """Walk the 5-step live demo in headless Chromium <=90s with 0 console errors & 0 501s."""
    from playwright.sync_api import sync_playwright

    _, frontend_url = target_urls
    ARTIFACTS_UX_DIR.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_501s: list[str] = []
    http_4xx_5xx: list[str] = []

    t0 = time.monotonic()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        def _on_response(resp) -> None:
            if resp.status == 501:
                http_501s.append(f"501 {resp.url}")
            if resp.status >= 400:
                http_4xx_5xx.append(f"{resp.status} {resp.url}")

        page.on("response", _on_response)

        # Step 1: Load Command Center on clean dataset3 run at 4x speed
        page.goto(f"{frontend_url}/", wait_until="domcontentloaded")
        page.get_by_label("Replay run picker").wait_for(timeout=15000)
        page.get_by_label("Replay run picker").select_option("dataset3")
        page.get_by_role("button", name="4x").click()
        guided = page.get_by_test_id("guided-demo-panel")
        restart_btn = page.get_by_role("button", name="Try a sensor failure (Guided Demo)")
        guided.or_(restart_btn).first.wait_for(state="visible", timeout=15000)
        if not guided.is_visible() and restart_btn.is_visible():
            restart_btn.click()
        guided.wait_for(state="visible", timeout=15000)
        guided.get_by_role("button", name="Start: Acoustic Noise").click()
        page.screenshot(path=str(ARTIFACTS_UX_DIR / "golden_step1_normal.png"), full_page=True)

        # Step 2: Inject headline ACOUSTIC NOISE -> wait for backend-confirmed step 2 completion
        guided.get_by_role("button", name="Inject Acoustic Noise").click()
        guided.get_by_text("Done").nth(1).wait_for(timeout=15000)
        page.screenshot(
            path=str(ARTIFACTS_UX_DIR / "golden_step2_acoustic_noise.png"),
            full_page=True,
        )

        # Step 3: Inject second fault -> wait for backend-confirmed abstention (step 3 completion)
        guided.get_by_role("button", name="Add Second Fault (Abstain)").click()
        guided.get_by_text("Done").nth(2).wait_for(timeout=15000)
        page.screenshot(path=str(ARTIFACTS_UX_DIR / "golden_step3_abstain.png"), full_page=True)

        # Step 4: Reconnect & recover -> HEALTHY latency readout + Reveal scoreboard
        guided.get_by_role("button", name="Reconnect & Recover").click()
        guided.get_by_test_id("guided-recovery-latency").wait_for(timeout=25000)
        latency_text = guided.get_by_test_id("guided-recovery-latency").inner_text()
        assert "HEALTHY:" in latency_text and "ms" in latency_text
        page.get_by_test_id("latest-reveal-summary").wait_for(timeout=15000)
        reveal_txt = page.get_by_test_id("latest-reveal-summary").inner_text()
        assert "We estimated" in reveal_txt and "Inside 90% band:" in reveal_txt
        page.screenshot(
            path=str(ARTIFACTS_UX_DIR / "golden_step4_recovered.png"),
            full_page=True,
        )

        # Step 5: Verify Failure Lab, Research Bench, and 404 route (0 console errors)
        page.get_by_role("link", name="Failure Lab").click()
        page.get_by_text(
            "Precomputed scenarios generated by the real fault injector"
        ).first.wait_for(timeout=10000)
        page.get_by_role("link", name="Research Bench", exact=True).click()
        page.get_by_text("Clean multi-modal operation").first.wait_for(timeout=10000)
        page.get_by_text("UniformRandomNull").first.wait_for(timeout=5000)
        page.screenshot(path=str(ARTIFACTS_UX_DIR / "golden_step5_bench.png"), full_page=True)

        # Verify designed 404 page & Back to Command Center navigation
        page.goto(f"{frontend_url}/nonexistent-route-v2", wait_until="domcontentloaded")
        page.get_by_test_id("not-found-page").wait_for(timeout=10000)
        assert "404" in page.get_by_test_id("not-found-page").inner_text()
        page.get_by_role("link", name="Back to Command Center").click()
        page.get_by_label("Replay run picker").wait_for(timeout=10000)

        # Verify 390px mobile horizontal overflow invariant on Command Center
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        overflow = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
        assert overflow <= 0, f"Horizontal overflow detected at 390px: {overflow}px"

        context.close()
        browser.close()

    elapsed_s = time.monotonic() - t0
    assert elapsed_s <= 90.0, f"Golden path took {elapsed_s:.2f}s (> 90s budget)"
    assert console_errors == [], f"Console errors seen: {console_errors}"
    assert page_errors == [], f"Uncaught page errors seen: {page_errors}"
    assert http_501s == [], f"Forbidden 501 responses seen: {http_501s}"
    assert http_4xx_5xx == [], f"Unexpected HTTP >=400 responses seen: {http_4xx_5xx}"
