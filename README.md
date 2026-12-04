# TARANG

**When Sensors Fail, Intelligence Continues.**

Multimodal selective prediction and sensor-health-conditioned fusion for CNC machining state estimation under sensor degradation, disconnection, and recovery (SNH'26 AI-04 SenseFusion).

> **Test-Isolation Status:** All reported metrics in this repository come strictly from **DEV cross-run folds** (`train+val`, 9 non-empty runs, `799` windows) of the Kaggle `imi_vm20i` MSM subset. Held-out outer test runs (`dataset4`, `dataset5`, `169` windows) remain sealed awaiting human freeze approval (`FREEZE-GATE` / `NIGHT-3B`).

---

## Key Capabilities & System Architecture

```text
  Signals (32-pt replay + 147 features + Signal DNA health features)
     │
     ├──► Signal DNA Health Monitor (Isotonic-calibrated RF/HGB, n_jobs=1)
     │       └─ Per-modality reliability [0, 1] + fault type
     │
     ├──► Recovery State Machine (FAILED -> PROBATION [5 clean windows] -> RESTORING -> HEALTHY)
     │       └─ Weight multipliers (0.0 in FAILED/PROBATION; 0.25 -> 0.50 -> 0.75 -> 1.00 ramp)
     │
     └──► Pure-NumPy Fusion & Trust Engine (zero PyTorch runtime import)
             ├─ Causal Ridge residualization + 32-d MLP encoders per modality
             ├─ Reliability-gated fusion (weights >= 0, sum = 1.0 across available physical sensors; mtconnect = 0.0)
             ├─ Temperature-scaled probabilities (T_deploy = 9.999995)
             └─ Evidence-sufficiency abstention (sensor_health_only: abstain when < 2 physical sensors >= 0.55)
```

### Modalities & Dataset (`imi_vm20i`, CC BY 4.0)
- **Dataset**: Kaggle [`manufuturetoday/multi-sensor-for-metal-milling-anomaly`](https://www.kaggle.com/datasets/manufuturetoday/multi-sensor-for-metal-milling-anomaly) (`imi_vm20i`).
- **3 Physical Modalities**:
  - **Vibration** (`acc.csv`, `51,200 Hz`, 2-axis)
  - **Acoustic** (`s0/s1/s2.wav`, `48,000 Hz`, 3-channel)
  - **Electrical Power** (`watt` / `energy` in `mtc.csv`, `WATT` @ `~6.85–6.95 Hz`; direct electrical current `AMPERE` is unavailable on `imi_vm20i`)
- **Auxiliary Context**: **MTConnect** machine metadata (`spindle_rpm`, `feed_mm_min`, tool state, axis loads) is separated from physical sensors and always assigned fusion weight `0.0`.
- **Clean-Clone Demo Bundle (`backend/demo_data/`)**: Committed CC BY 4.0 DEV subset (`dataset16`, `dataset17`, `dataset3`, `181` 1.0 s windows; `dataset4`/`dataset5` excluded) with precomputed `fault_bank.parquet` (`793,090 B`, `2,896` rows across `8` fault presets × `{0.5, 1.0}` severity × `181` demo windows).

---

## DEV Evaluation Summary (`E1`–`E7`, 5 Seeds `[42..46]`)

Metrics below come from `backend/model_store/experiments/E1.json`–`E7.json` (`ml/results/trust_calibration_dev.json`, `ml/results/recovery_e6_e7_dev.json`), evaluated strictly on **DEV group folds** (`dataset4`/`dataset5` untouched):

| Scenario | Method | Macro-F1 | ECE (15-bin) | Brier | Coverage | Selective Risk | Retention |
|---|---|---|---|---|---|---|---|
| **E1** (Clean) | `B1_acoustic` | `0.3757` | `0.4788` | `1.0480` | `1.0000` | `0.6045` | `1.0000` |
| **E1** (Clean) | `B4_mask_aware` | `0.3771` | `0.4803` | `1.0633` | `1.0000` | `0.5950` | `1.0000` |
| **E1** (Clean) | **`TARANG` (`trial 13`)** | `0.3511` | **`0.0345`** | `0.6651` | `0.9950` | `0.6294` | `1.0000` |
| **E1–E5** Null | `UniformRandomNull` | `0.3316` | `0.0517` | `0.6667` | `1.0000` | `0.6670` | `1.0000` |
| **E2** (Vib Drop)* | `B4_mask_aware` | `0.3283` | `0.4845` | `1.0554` | `1.0000` | `0.6603` | `0.8704` |
| **E2** (Vib Drop)* | **`TARANG` (`trial 13`)** | `0.5212` | `0.1573` | `0.6454` | `0.7222` | `0.4950` | `1.4944` |
| **E3** (Aco Noise `0.6`) | `B4_mask_aware` | `0.2320` | `0.5040` | `1.1229` | `1.0000` | `0.6478` | `0.6154` |
| **E3** (Aco Noise `0.6`) | **`TARANG` (`trial 13`)** | **`0.2569`** | **`0.1296`** | `0.6863` | `0.7297` | `0.7640` | `0.7409` |
| **E4** (Power Drop) | `B4_mask_aware` | `0.3778` | `0.4806` | `1.0516` | `1.0000` | `0.5952` | `1.0021` |
| **E4** (Power Drop) | **`TARANG` (`trial 13`)** | `0.3519` | **`0.0340`** | `0.6647` | `0.9725` | `0.6366` | `1.0020` |
| **E5** (Dual Vib+Aco Noise) | `B4_mask_aware` | `0.2067` | `0.4769` | `1.0908` | `1.0000` | `0.6716` | `0.5488` |
| **E5** (Dual Vib+Aco Noise) | **`TARANG` (`trial 13`)** | `0.2567` | `0.0831` | `0.6762` | **`0.0000`** | **`0.0000`** | `0.7368` |

*\*Important `E2` note*: TARANG's score increasing when vibration is removed reflects **cross-run vibration domain shift** across CNC runs, **not** fault resilience.

- **Signal DNA & Fault Bank (DEV)**: `2.54%` clean false-alarm rate on 32-pt replay signals (`ml/results/signal_dna_repaired.json`), `0/5` natural MTConnect power gaps flagged as faults (Clopper-Pearson 95% CI `[0.0, 0.5218]`), and `8/8` presets in `backend/demo_data/fault_bank.parquet` strictly reduce reliability with severity (`noise_acoustic`: `0.9976 -> 0.4613 -> 0.1379`).
- **Recovery Handshake (`E6` / `E7`)**: Mean `8.0` windows (`257.09 ms`) across completed recoveries (`2/3` demo runs finished within run length), lower transition flip rate vs abrupt recovery (`0.3565 < 0.3828`), and `0/9` false restores on drifted sensors in `E7`.
- **Honest Negative Results & Limitations**:
  - Cross-run machine-state classification (`E1` `Macro-F1 = 0.3511`) remains near the uniform random null (`0.3316`); TARANG does **not** beat `B4_mask_aware` on overall multiclass accuracy.
  - Calibrated confidence (`AUROC 0.5075`, 95% CI `[0.3600, 0.7130]`) and Mahalanobis OOD distance (`AUROC 0.5943`, 95% CI `[0.4844, 0.7448]`) overlap `0.5`, so runtime abstention uses **`sensor_health_only`** (`>= 2` healthy physical modalities at `>= 0.55`).
  - Ghost Channel embedding reconstruction (`DEFECT-03`) trails the healthy mean-embedding baseline across modalities and remains **disabled** at runtime.
  - Spindle-order spectral normalization (`ml/results/spindle_order_dev.json`) overlaps uniform chance (`95% CI [0.2702, 0.6019]`) and was not adopted.
  - Dry-run pure-NumPy runtime export (`ml/promote.py --dry-run`) matches PyTorch within `<= 5.17e-8` (`raw_probs`) and `<= 3.34e-8` (`weights`); promotion of `v0.1.0` into `backend/model_store/` is pending `NIGHT-3B`, so backend startup currently uses `SignalDNAHealthProvider` + `tarang-dataset-availability-only` fallback when `MODEL_DIR/current` is absent.

---

## Local Quickstart (Clean Clone)

The backend runs directly from committed `backend/demo_data/` and `backend/model_store/` without downloading raw Kaggle files.

### 1. One-time repo setup
```bash
bash scripts/setup.sh
```

### 2. Backend (FastAPI + WebSocket)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-runtime.txt
TARANG_ENV=development REPLAY_SOURCE=dataset uvicorn app.main:app --reload --port 8000
```

### 3. Frontend (React + TypeScript + Vite)
```bash
cd frontend
npm ci
VITE_API_BASE_URL=http://localhost:8000 npm run dev
```
Open `http://localhost:5173`.

### 4. Local Docker Container (Matches Render Config)
```bash
docker compose up --build api
```
Serves `http://localhost:10000` (`TARANG_ENV=prod`, `REPLAY_SOURCE=dataset`, torch-free runtime, SQLite `/tmp/tarang.db`).

---

## Verification & Reproduction

Run the full CI mirror locally (backend `ruff` + `pytest`, frontend `eslint` + `tsc` + `vitest` + `vite build`):
```bash
bash scripts/verify.sh        # or scripts/verify.sh --fast
```

Run DEV ML benchmarks & dry-run NumPy export (requires processed features under `data/processed/`):
```bash
python -m ml.run_experiments --all --seeds 5 --split dev
python -m ml.promote --version v0.1.0 --dry-run
```

Run security & chaos test suites from repository root (`PYTHONPATH=backend`):
```bash
pytest tests/security tests/chaos -q -m "not slow"
```

---

## Repository Map & API Overview

| Path | Purpose |
|---|---|
| `backend/app/main.py` | Hardened FastAPI app, session isolation, rate limits (`120/min` session+IP), CORS & headers |
| `backend/app/services/` | `DatasetFrameSource`, `FaultService` (`fault_bank.parquet`), `RecoveryService`, `InferenceService` (`numpy_runtime`), `ReplayService` |
| `backend/app/api/routes/` | REST (`/health`, `/api/machines`, `/api/runs`, `/api/replay/*`, `/api/sensors/health`, `/api/fusion/weights`, `/api/trust/latest`, `/api/failures*`, `/api/recovery/*`, `/api/experiments*`, `/api/events`) + `/ws/stream` |
| `backend/demo_data/` | Derived CC BY 4.0 `imi_vm20i` replay & precomputed fault bank bundle |
| `backend/model_store/` | `signal_dna.joblib`, `model_manifest.json`, and stored `experiments/E1.json`–`E7.json` |
| `frontend/src/` | Command Center, Signals & Fusion, Failure Lab, Research Bench UI (`vercel.json` SPA rewrites) |
| `ml/` | Training, baselines (`B1`–`B4`), calibration, fault injector, recovery eval, and `ml/promote.py` |
| `docs/deployment.md` | **Render Free Docker + Vercel Hobby** production settings, env vars, and live smoke commands |

---

## Deployment

Production hosting targets **Render (Free Docker Web Service)** for `backend/Dockerfile` (`PORT=10000`, repo-root context) and **Vercel (Hobby)** for `frontend/`. See **[docs/deployment.md](docs/deployment.md)** for dashboard configuration, exact environment variables, and smoke tests.
