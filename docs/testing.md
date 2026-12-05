# TARANG — Testing & Verification Guide

All verification scripts and test suites run deterministically without requiring GPUs (`n_jobs=1`, pure-NumPy runtime) and never touch sealed outer-test runs (`dataset4`, `dataset5`).

---

## 1. Standard Project Gate (`scripts/verify.sh`)

```bash
bash scripts/verify.sh
```

Executes sequentially:
1. `ruff check` across `backend/`
2. `pytest -q` across `backend/tests/` (`api/`, `contracts/`, `data/`, `leakage/`, `ml/`)
3. Frontend `npm run lint` (`eslint .`, zero errors & zero warnings)
4. Frontend `npm run typecheck` (`tsc -b --noEmit`)
5. Frontend `npm run test` (`vitest --run` across `9` suites, `33` tests)
6. Frontend `npm run build` (`vite build`)

---

## 2. Security, Chaos & End-to-End Test Suites

Run from repository root with `PYTHONPATH=.:backend`:

```bash
# Security, Adversarial Chaos, Data Anomalies, Concurrency, DoS, CSWSH & Contracts
pytest -v -m "not slow" tests/security tests/chaos backend/tests/contracts backend/tests/leakage

# Extended multi-minute memory/cursor soak test
pytest -v -m slow tests/chaos/test_soak.py

# Headless Playwright Golden-Path E2E (spawns ephemeral FastAPI + Vite preview or uses live URLs)
pytest -v tests/e2e/test_golden_path_playwright.py tests/e2e/test_dod.py
```

Running against live deployed URLs once provisioned:

```bash
TARANG_BACKEND_URL="https://<your-render-service>.onrender.com" \
TARANG_FRONTEND_URL="https://<your-vercel-domain>.vercel.app" \
pytest -v tests/e2e/test_golden_path_playwright.py
```

---

## 3. Reproducible Metric Tables (`scripts/results_to_md.py`)

```bash
python scripts/results_to_md.py
```

Generates DEV-only `E1–E7` and calibration/recovery Markdown summaries straight from `backend/model_store/experiments/` and `ml/results/`.
