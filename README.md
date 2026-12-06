# TARANG (तरंग)

**When Sensors Fail, Intelligence Continues.**

A reliability-aware multimodal monitor for CNC milling using real vibration, acoustic and electrical-power data (MSM `imi_vm20i`, Kaggle `CC BY 4.0`). Every dashboard readout binds directly to FastAPI REST and WebSocket endpoints without fabricated predictions or synthetic confidence.

1. **Detect:** a per-sensor health model (Signal DNA) spots dropout, noise, drift, stale and saturated signals.
2. **Reliability:** each sensor gets a `0`-to-`1` score that sets its fusion weight; a faulty sensor goes to `0` and healthy ones carry on.
3. **Infer:** when a sensor is lost, a history-based estimator (`history_hold_conformal`) gives a temporary feature estimate with a 90% conformal band (leave-run-out `R²` `0.33–0.56`, empirical band coverage `0.88–0.89`). It is always labelled **`INFERRED`**, never `OBSERVED`. With fewer than 2 healthy sensors the system abstains.
4. **Recover and reveal:** a probation-and-ramp handshake (`FAILED -> PROBATION -> RESTORING -> HEALTHY`) restores the sensor (`0` of `9` false restores), and the app reveals how far the estimate was from the real sensor value.

**Repo:** https://github.com/maitray-agrawal/Tarang · **Live:** https://astra-tarang.vercel.app · **Video:** https://youtu.be/juQ7nXV7CEk · **Deployed SHA:** [`/version`](https://tarang-api-555m.onrender.com/version)

![TARANG Live Dashboard Mid-Demo (Acoustic Fault & Abstention)](docs/img/screenshot.png)

**Honest scope:** Learned cross-modal models did not beat the history estimate, so we ship the simple one (`running_mean_history` + 90% conformal bounds; useful for short gaps only, and raw waveforms are never reconstructed). Multiclass classification and confidence stay near chance / near-uniform on 9 development runs; the 2 outer test runs (`dataset4`, `dataset5`) remain sealed and untouched.

**What is live:** The Signal DNA health model, Ghost Channel v2 conformal estimator (`observed=false, inferred=true`), sensor-health abstention, and gated recovery run live (`tarang-dataset-availability-only`), while the fusion classifier is DEV-only and not promoted. See **[docs/NUMBERS_FOR_SUBMISSION.md](docs/NUMBERS_FOR_SUBMISSION.md)** for the verified metrics and claim boundaries.

---

## System Architecture

![TARANG System Architecture](docs/img/architecture.png)

```mermaid
flowchart LR
    DS["Dataset Window Source<br/>(1.0s windows, 0.5s or natural hop)"] -->|"Active fault lookup"| FB["Fault Bank<br/>(backend/demo_data/fault_bank.parquet)"]
    FB -->|"147 features + 32-pt signals"| SDNA["Signal DNA Health Provider<br/>(n_jobs=1, threadpool_limits=1)"]
    SDNA -->|"r_m in [0,1], failure_type, drift z"| REC["Recovery State Machine<br/>FAILED -> PROBATION(N=5) -> RESTORING(0.25..1.0) -> HEALTHY"]
    REC -->|"Effective multiplier x gate"| INF["InferenceService<br/>(NumPy ensemble or availability-only fallback)"]
    INF -->|"Weights w_m, confidence, abstain_reason"| API["FastAPI REST + /ws/stream<br/>(per-session RLock, CSWSH/XFF hardened)"]
    API -->|"Live frames / snapshots"| UI["React 19 + Vite UI<br/>(Command Center, Signals, Failure Lab, Research Bench)"]
    UI -.->|"Unreachable >10s"| OFF["Offline Recording Fallback<br/>(frontend/public/demo-recording.json)"]
```

### Modalities & Dataset ([docs/dataset-and-licence.md](docs/dataset-and-licence.md))
- **Source Dataset**: Kaggle [`manufuturetoday/multi-sensor-for-metal-milling-anomaly`](https://www.kaggle.com/datasets/manufuturetoday/multi-sensor-for-metal-milling-anomaly) (`imi_vm20i`, CC BY 4.0).
- **Physical Modalities**:
  - **Vibration** (`acc.csv`, `51,200 Hz`, 2-axis)
  - **Acoustic** (`s0/s1/s2.wav`, `48,000 Hz`, 3-channel)
  - **Electrical Power** (`watt` / `energy` in `mtc.csv`, `~6.85–6.95 Hz`; direct current `AMPERE` unavailable on `imi_vm20i`)
- **Auxiliary Context**: **MTConnect** context (`spindle_rpm`, `feed_mm_min`, tool state) kept isolated from physical fusion weights (`weight = 0.0`).
- **Clean-Clone Demo Bundle (`backend/demo_data/`)**: Derived DEV demo subset (`dataset16`, `dataset17`, `dataset3`, `181` windows) + `fault_bank.parquet` (`793,090 B`, `2,896` rows across `8` presets × `{0.5, 1.0}`).

---

## DEV Benchmark Summary (`E1`–`E7`, 5 Seeds `[42..46]`)

Regenerate these DEV tables directly from JSON artifacts using:
```bash
python scripts/results_to_md.py
```

| Scenario (DEV, n=799) | Method | Macro-F1 | ECE (15-bin) | Brier | UniformNull ECE / Brier | StratifiedNull ECE / Brier | Coverage | Selective Risk | Retention |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| **E1** (Clean) | `B1_acoustic` | `0.3757` | `0.4788` | `1.0480` | — | — | `1.0000` | `0.6045` | `1.0000` |
| **E1** (Clean) | `B4_mask_aware` | `0.3771` | `0.4803` | `1.0633` | — | — | `1.0000` | `0.5950` | `1.0000` |
| **E1** (Clean) | **`TARANG` (`trial 13`)** | `0.3511` | `0.0777` | `0.6744` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `0.9950` | `0.6294` | `1.0000` |
| **E1–E5** Null | `UniformRandomNull` | `0.3316` | `0.0517` | `0.6667` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `1.0000` | `0.6670` | `1.0000` |
| **E1–E5** Null | `StratifiedRandomNull` | `0.3328` | `0.0000` | `0.6620` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `1.0000` | `0.6624` | `1.0000` |
| **E2** (Vib Drop)* | `B4_mask_aware` | `0.3283` | `0.4845` | `1.0554` | — | — | `1.0000` | `0.6603` | `0.8704` |
| **E2** (Vib Drop)* | **`TARANG` (`trial 13`)** | `0.5212` | `0.2190` | `0.6529` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `0.7222` | `0.4950` | `1.4944` |
| **E3** (Aco Noise `0.6`) | `B4_mask_aware` | `0.2320` | `0.5040` | `1.1229` | — | — | `1.0000` | `0.6478` | `0.6154` |
| **E3** (Aco Noise `0.6`) | **`TARANG` (`trial 13`)** | `0.2569` | `0.1430` | `0.6964` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `0.7297` | `0.7640` | `0.7409` |
| **E4** (Power Drop) | `B4_mask_aware` | `0.3778` | `0.4806` | `1.0516` | — | — | `1.0000` | `0.5952` | `1.0021` |
| **E4** (Power Drop) | **`TARANG` (`trial 13`)** | `0.3519` | `0.0882` | `0.6739` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `0.9725` | `0.6366` | `1.0020` |
| **E5** (Dual Vib+Aco Noise) | `B4_mask_aware` | `0.2067` | `0.4769` | `1.0908` | — | — | `1.0000` | `0.6716` | `0.5488` |
| **E5** (Dual Vib+Aco Noise) | **`TARANG` (`trial 13`)** | `0.2567` | `0.0888` | `0.6832` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | **`0.0000`** | **`0.0000`** | `0.7368` |
| **E6** (Ramped Recovery) | `TARANG_ramped_recovery` | `0.3511` | `0.0777` | `0.6744` | `0.0517` / `0.6667` | `0.0000` / `0.6620` | `0.6667` | `0.3565` | `8.0` windows |

*\*Important `E2` note*: TARANG rising without vibration reflects **cross-run vibration domain shift**, **not** fault resilience (see [docs/claims-policy.md](docs/claims-policy.md)).
> **Calibration Limitation:** Temperature search hit its upper bound (`~10.0`, fold temperatures `[7.4409, 7.8685, 5.0044, 10.0000, 10.0000]`, `T_deploy = 9.999995`), so `E1..E5` nested fold-scored ECE/Brier sit near the uniform/stratified nulls (`UniformRandomNull` ECE `0.0517`, Brier `0.6667`; `StratifiedRandomNull` ECE `0.0000`, Brier `0.6620`). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health. Note: `E1..E5.json` reports 5-seed mean nested ECE/Brier (`0.0777` / `0.6744` on `E1`), while `trust_calibration_dev.json` reports single-seed OOF `E1` ECE `0.0594` / Brier `0.6733` (`E1–E4` pooled ECE `0.0898` / Brier `0.6736`).

### Calibration, Recovery & Honest Negative Results ([docs/claims-policy.md](docs/claims-policy.md))
- **Near-Uniform Temperature Calibration & Abstention Gate**: Nested temperature search reached its upper bound (`~10.0`; `E1` 5-seed ECE `0.0777`, Brier `0.6744`, and single-seed OOF ECE `0.0594`, Brier `0.6733` vs `UniformRandomNull` ECE `0.0517`, Brier `0.6667` and `StratifiedRandomNull` ECE `0.0000`, Brier `0.6620`). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health. Calibrated confidence (`AUROC 0.5075`, 95% CI `[0.3600, 0.7130]`) and Mahalanobis OOD (`AUROC 0.5943`, 95% CI `[0.4844, 0.7448]`) both overlap `0.5` on `E1–E4`; runtime abstention therefore enforces **`sensor_health_only`** (`>= 2` healthy physical modalities at `reliability >= 0.55`).
- **Ghost Channel v1 (`DEFECT-03`) & Spindle-Order**: Both trailed baselines/nulls and remain disabled in fusion.
- **Ghost Channel v2 Feature Reconstruction (`ml/reconstruct.py`, DEV LORO, `ml/results/reconstruction_dev.json`)**: When a physical modality fails, TARANG provides a **temporary, uncertainty-bounded estimate of that modality's window feature vector** (never raw waveforms, never fused into state confidence, and strictly marked `observed=false`, `inferred=true`). Cross-modal `ridge_cross_modal` (R² `-0.2021` to `-0.5098`), `pls_cross_modal` (R² `-0.0199` to `-0.2783`), and `stacked_blend` were **rejected** because `stacked_blend` failed to beat simple within-run history with a 95% run-cluster CI excluding zero (vibration Δ `-0.0638` `[-0.1500, +0.0072]`, acoustic Δ `+0.0171` `[-0.0634, +0.0878]`, power Δ `-0.0417` `[-0.0831, +0.0032]`). TARANG therefore adopts **`history_hold_conformal`** (`running_mean_history`, nested `K=10/5/10`) with split-conformal 90% intervals:
  - **Vibration (`K=10`, 30 features):** nRMSE `0.7299` `[0.4971, 1.0081]`, R² `0.4381`, empirical 90% coverage **`0.8818`** (dips to `0.6984` on shifted run `dataset16`).
  - **Acoustic (`K=5`, 84 features):** nRMSE `0.6487` `[0.5262, 0.7364]`, R² `0.5584`, empirical 90% coverage **`0.8918`** (dips to `0.7711` on `dataset18`).
  - **Power (`K=10`, 8 features):** nRMSE `0.7882` `[0.5678, 0.9343]`, R² `0.3341`, empirical 90% coverage **`0.8914`** (dips to `0.8163` on `dataset27`).
  - **What Reconstruction Does vs. Does Not Do:** Computes temporary feature estimates + 90% conformal bounds while waiting for sensor recovery and emits `reconstruction_reveal` (estimated vs observed error and band hit/miss) on reconnection. It **does not** reconstruct raw `51.2 kHz`/`48 kHz` waveforms, guarantee conditional 90% coverage on out-of-distribution runs, or improve classification accuracy.
- **Recovery (`E6` / `E7`)**: Mean `8.0` windows (`257.09 ms`) across completed DEV recoveries (`2/3` runs finished ramp within run span), lower flip rate (`0.3565 < 0.3828` abrupt), and **`0/9` false restores** on drifted probes (`E7`).
- **Pure-NumPy Export Parity**: `--dry-run` export (`403,508 B`) verified `<= 5.17e-8` (`raw_probs`) / `<= 3.34e-8` (`weights`) vs PyTorch; zero `torch` in runtime container.

---

## Verification and hardening

- **Clean-clone proof:** A fresh `git clone` builds from [backend/Dockerfile](backend/Dockerfile) with zero `data/`, `artifacts/`, `.env`, or `torch`; runs in a `512 MB` (`--memory=512m`) container on `PORT=10000` (idle RSS `301.2 MiB`, post-E2E `300.3 MiB`, post-chaos `295.5 MiB`, `OOMKilled=false`); end-to-end Playwright passes in `12.66 s` (`~12.7 s`), time-to-first-frame `656 ms` desktop / `703 ms` mobile. Deployed commit metadata is exposed live at [`/version`](https://tarang-api-555m.onrender.com/version).
- **Judge-path simulations (`desktop 1440×900`, `390×844` mobile, `Slow 3G`, `double-click`, `two-tabs`, `40 s backend asleep`):** All 6 scenarios complete the 4-step demo (acoustic noise → `INFERRED` conformal band → 2nd fault abstention → reconnect & reveal) and designed `404` route with `0` console/page errors, `0 px` horizontal overflow, and `0` serious/critical `axe-core` violations; stopping the backend container triggers the honest `"Backend waking up"` banner and recovers automatically to `"WS Stream Active"` on restart.
- **Chaos:** `15` rapid WebSocket connect/recv/ping/disconnect storm cycles and `50/50` precomputed fault-inject-and-reconnect cycles succeed with `0` inferred values flagged `observed`; invalid JSON returns `422`, oversized payload (`>16 KB`) returns `413`, unknown run ID returns `404`, and disallowed origins (`https://evil.example`) omit `Access-Control-Allow-Origin`.
- **Security and supply chain:** `npm audit` `0` vulnerabilities, `pip-audit` `0` known CVEs, `bandit -ll` `0` Medium/High findings, full `git log -p --all` regex secret scan `0` hits, `/docs` & `/openapi.json` disabled (`404`) in `TARANG_ENV=prod`, and `0` source maps (`*.map`) or local path leaks in `frontend/dist/`.
- **Tests:** `114` backend pytest, `36` frontend Vitest (`10` files), and `58` root security, chaos, contract, leakage, DoD, and Playwright E2E checks passing.

These checks prove robustness and honest labelling, not classification accuracy.

---

## Replay Timing, Performance & Security Highlights

- **Variable-Hop Replay Fidelity**: On uniform `dataset3`, WebSocket streaming matches `1x` (`512.09 ms` median / `1.95 fps`), `2x` (`256.34 ms` / `3.90 fps`), and `4x` (`135.68 ms` / `7.37 fps`); on irregular `dataset16` (`2x`), measured WS gaps track true source hops (`3.5s -> 1751.2 ms`, `4.5s -> 2268.5 ms`).
- **Lighthouse Desktop & Accessibility**: Performance **`99`**, Accessibility **`100`**, Best Practices **`96`**, `CLS 0.001`, `FCP 0.6s`; `axe-core` scan reports `0` violations and `0 px` overflow across `1440×900`, `1024×768`, `768×900`, `390×844`, and `200%` zoom.
- **Security Hardening ([docs/security.md](docs/security.md))**: `pip-audit` (`0` CVEs), `bandit -ll` (`0` Medium/High), `npm audit` (`0` vulnerabilities across `298` deps), production CSWSH WebSocket `Origin` guard + rightmost `X-Forwarded-For` parsing (`DEFECT-14`), `(session_id + IP)` `120/min` mutation rate limiting, strict query checking allowing `utm_*` tracking params (`422` otherwise).

---

## Local Quickstart (Clean Clone)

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
Open `http://localhost:5173` (see **[docs/demo-script.md](docs/demo-script.md)** for the 4-step demo walkthrough and **[docs/qa-prep.md](docs/qa-prep.md)** for technical Q&A).

### 4. Local Docker Container (Matches Render Config)
```bash
docker compose up --build api
```
Serves `http://localhost:10000` (`TARANG_ENV=prod`, `REPLAY_SOURCE=dataset`, torch-free runtime, non-root `appuser`, SQLite `/tmp/tarang.db`).

---

## Verification & Documentation Map

- `bash scripts/verify.sh` — full backend (`ruff` + `pytest`) + frontend (`eslint` + `tsc` + `vitest` + `vite build`) CI mirror ([docs/testing.md](docs/testing.md)).
- `pytest tests/security tests/chaos -v -m "not slow"` — security, chaos, concurrency, and regression checks.
- `pytest tests/e2e/test_golden_path_playwright.py tests/e2e/test_dod.py -v` — 5-step Playwright E2E and DoD suite.
- `python scripts/results_to_md.py` — regenerate DEV result tables cleanly from artifacts.

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | End-to-end backend, ML runtime, recovery machine, and frontend architecture |
| [docs/reconstruction.md](docs/reconstruction.md) | Ghost Channel v2 LORO study, conformal bounds, gap degradation & negative findings |
| [docs/api-reference.md](docs/api-reference.md) | FastAPI REST & WebSocket `/ws/stream`, `/version`, `/api/reconstruction/latest` specs |
| [docs/deployment.md](docs/deployment.md) | Render Free Docker + Vercel Hobby env vars, CI/CD, and smoke commands |
| [docs/demo-script.md](docs/demo-script.md) | Live pitch flow (`ACOUSTIC NOISE` -> 2nd fault Abstain -> Reconnect recovery -> Offline fallback) |
| [docs/claims-policy.md](docs/claims-policy.md) | Honesty guardrails, `E2` domain-shift framing, and negative results |
| [docs/dataset-and-licence.md](docs/dataset-and-licence.md) | `imi_vm20i` CC BY 4.0 specs, run-level splits, and `dataset4/5` seal |
| [docs/security.md](docs/security.md) | CSWSH origin guard, rightmost XFF, rate limits, XSS/DOM hygiene, SAST |
| [docs/testing.md](docs/testing.md) | Test suites (`verify.sh`, security/chaos, Playwright E2E) & commands |
| [docs/qa-prep.md](docs/qa-prep.md) | 32 judge & technical cross-examination questions grounded in artifacts |
| [docs/NUMBERS_FOR_SUBMISSION.md](docs/NUMBERS_FOR_SUBMISSION.md) | Verified submission metrics table, JSON source paths, and do-not-claim list |

---

## AI-Tool Disclosure & Deployment Hosting

- Built with AI-assisted engineering workflows (`Antigravity`), with every metric, split invariant, and security boundary verified via deterministic unit, integration, chaos, E2E Playwright, and static-analysis suites.
- Production runs on **Render Free Docker Web Service** (`backend/Dockerfile`, `PORT=10000`, repo-root context) and **Vercel Hobby** (`frontend/`). Because `.github/workflows/keepalive.yml` only pings `/health` every 12 hours, an **external 5-minute uptime monitor on `/health`** (`https://tarang-api-555m.onrender.com/health`) is recommended so Render's free instance does not sleep between demo visits.
