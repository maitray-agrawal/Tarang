# TARANG Deployment Guide — Render + Vercel

Production hosting topology on branch `main` (`maitray-agrawal/Tarang`):

- **Backend**: Render Free Docker Web Service
- **Frontend**: Vercel Hobby (Vite React SPA)

No secrets are committed to Git. Live verification against deployed URLs cannot run until the hosting projects are created and credentials/URLs are configured.

---

## 1. Backend — Render Free Docker Web Service

### Render Dashboard Settings
| Setting | Exact Value | Notes |
|---|---|---|
| Repository | `maitray-agrawal/Tarang` | Connect via Render GitHub App |
| Branch | `main` | Production branch |
| Environment / Language | `Docker` | Free instance type (`512 MB` RAM) |
| Root Directory | `.` (leave blank) | Uses **repository-root build context** |
| Dockerfile Path | `backend/Dockerfile` | Built with `docker build -f backend/Dockerfile .` |
| Auto-Deploy | `Yes` | Automatically deploys pushes to `main` |
| Health Check Path | `/health` | Returns `{"status": "ok", "version": "0.1.0", "model_loaded": ...}` |

### Docker Build & Container Runtime Details (`backend/Dockerfile` + `.dockerignore`)
- **Base image & architecture**: `FROM python:3.11-slim` (`linux/amd64` compatible; standard binary wheels in `backend/requirements-runtime.txt` — no `torch`, `xgboost`, `librosa`, `soundfile`, or `psycopg`).
- **Port & binding**: Uvicorn binds `0.0.0.0` and reads `${PORT:-10000}` (Render's default `PORT` is `10000`).
- **Ephemeral filesystem**: Container runs as non-root user `tarang` (uid `1000`) with `DATABASE_URL=sqlite:////tmp/tarang.db`. Runtime services only read baked assets under `/app/demo_data` and `/app/model_store`; nothing relies on persistent writes across restarts.
- **CPU / thread safety**: Inference uses pure NumPy (`app.models.fusion.numpy_runtime`) and single-threaded Signal DNA RF/HGB (`n_jobs=1` + `threadpool_limits(limits=1)` in `backend/app/sensor_intelligence/signal_dna.py`).
- **Packaged artifacts in image**:
  - `backend/demo_data/`: `fault_bank.parquet` (`8` presets × `{0.5, 1.0}` × `181` demo windows), `features_imi_vm20i.parquet`, `signal_store_imi_vm20i.parquet`.
  - `backend/model_store/`: `signal_dna.joblib`, `model_manifest.json`, and `experiments/E1.json`–`E7.json`.
  - **Note on promoted NumPy fusion weights (`v0.1.0`)**: Until `NIGHT-3B` promotes `v0.1.0/` and `current.txt` into `backend/model_store/`, `InferenceService` falls back cleanly to `tarang-dataset-availability-only` (`SignalDNAHealthProvider` still keeps `/health` `model_loaded: true`). Once promoted on `main`, Render's Docker build packages it automatically.

### Render Environment Variables
| Variable | Exact Expected Value / Format | Sensitive? | Notes |
|---|---|---|---|
| `TARANG_ENV` | `prod` | No | Enforces dataset replay, disables docs, disallows wildcard CORS |
| `REPLAY_SOURCE` | `dataset` | No | Forced in `prod`; `DevFrameSource` refuses to start |
| `PORT` | `10000` | No | Injected by Render (Dockerfile defaults to `10000`) |
| `DATABASE_URL` | `sqlite:////tmp/tarang.db` | No | Ephemeral container SQLite in writable `/tmp` |
| `MODEL_DIR` | `/app/model_store` | No | Resolved relative to container `/app` |
| `CORS_ORIGINS` | `https://<your-vercel-domain>.vercel.app` | No | Exact origin or comma-separated list (never `*` when `TARANG_ENV=prod`) |
| `ENABLE_DOCS_IN_PROD` | `false` | No | Keeps `/docs`, `/redoc`, `/openapi.json` returning `404` |
| `DATA_DIR` | *(omit or leave empty)* | No | Automatically resolves committed `/app/demo_data` |

*(Optional tuning defaults in `backend/app/core/config.py`: `MUTATION_RATE_LIMIT_PER_MIN=120`, `WS_MAX_TOTAL=20`, `WS_MAX_PER_IP=3`.)*

---

## 2. Frontend — Vercel Hobby

### Vercel Dashboard Settings
| Setting | Exact Value | Notes |
|---|---|---|
| Git Repository | `maitray-agrawal/Tarang` | Production branch: `main` |
| Framework Preset | `Vite` | |
| Root Directory | `frontend` | Reads `frontend/vercel.json` SPA rewrites |
| Install Command | `npm ci` | Node 20+ / 24 (`frontend/package-lock.json`) |
| Build Command | `npm run build` | Runs `tsc -b && vite build` |
| Output Directory | `dist` | |

### Vercel Environment Variables
| Variable | Exact Expected Value / Format | Sensitive? | Source Behavior |
|---|---|---|---|
| `VITE_API_BASE_URL` | `https://<your-render-service>.onrender.com` | No | Only HTTP/WS env var read in `frontend/src/api/client.ts` (no trailing slash) |

- **WebSocket derivation**: `frontend/src/api/client.ts` (`getWebSocketUrl`) automatically converts `https://...` → `wss://.../ws/stream` (and `http://...` → `ws://.../ws/stream`). `VITE_WS_URL` is **not** read by frontend source code.
- **No `localhost` in production**: Setting `VITE_API_BASE_URL` in Vercel Production prevents `client.ts`'s `?? 'http://localhost:8000'` dev default from targeting `localhost`. Do **not** set `VITE_USE_FIXTURES=1` in production.
- **SPA Routing**: `frontend/vercel.json` rewrites `/(.*)` → `/index.html` so direct loads or reloads on `/signals`, `/failures`, and `/bench` succeed instead of returning `404`.
- **Cold-start & WebSocket Resilience**: `frontend/src/hooks/useStream.ts` surfaces a waking-up indicator after `1.8 s`, connects `wss://.../ws/stream` with exponential backoff (`2 s → 4 s → 8 s → 15 s`), and polls `/api/trust/latest` every `2 s` if WebSocket disconnects.
- **Known pre-deploy gaps until `D4-FRONTEND-CORE` merges**:
  - Offline production fallback (`recordedDemoSession.json`) is not yet wired into `useStream.ts`; currently an unreachable API in a production build sets `connectionMode='disconnected'` (`currentFrame=null`).
  - `FailureLab.tsx` opportunistically calls `POST /api/whatif/run` (currently `404` on backend, handled cleanly by `FailureLab.tsx`'s error banner without blocking fault injection). `GET /api/trust/{window_id}` returns `501` in `trust.py` and is unused by the UI; all active UI routes (`/health`, `/api/machines`, `/api/runs`, `/api/replay/*`, `/api/sensors/health`, `/api/fusion/weights`, `/api/trust/latest`, `/api/failures*`, `/api/recovery/*`, `/api/experiments*`, `/api/events`, `/ws/stream`) return valid responses.

---

## 3. GitHub Actions CI/CD Secrets & Variables

In **Repository Settings → Secrets and variables → Actions**:
- **Variables**:
  - `BACKEND_URL` = `https://<your-render-service>.onrender.com`
  - `FRONTEND_URL` = `https://<your-vercel-domain>.vercel.app`
- **Secrets**:
  - `VERCEL_TOKEN` *(sensitive)*
  - `VERCEL_ORG_ID` *(sensitive / project metadata)*
  - `VERCEL_PROJECT_ID` *(sensitive / project metadata)*
  - `RENDER_DEPLOY_HOOK_URL` *(optional, sensitive)* — if omitted, `.github/workflows/cd.yml` relies on Render's native GitHub auto-deploy on `main` and still waits for `/health` before running `scripts/smoke.sh`.

---

## 4. Smoke-Test Commands (After Live URLs Exist)

Replace URLs with your provisioned endpoints:

```bash
export BACKEND_URL="https://<your-render-service>.onrender.com"
export FRONTEND_URL="https://<your-vercel-domain>.vercel.app"

# 1. Automated full REST + CORS + SPA route smoke suite
bash scripts/smoke.sh "$BACKEND_URL" "$FRONTEND_URL"

# 2. Verify CORS preflight / response header specifically rejects other origins and allows Vercel
curl -i -H "Origin: $FRONTEND_URL" "$BACKEND_URL/health"
curl -i -H "Origin: https://evil.example" "$BACKEND_URL/health"

# 3. Verify live WSS (/ws/stream) handshake + initial frame + ping/pong
python3 - <<'PY'
import asyncio, json, os, websockets  # pip install websockets if needed

async def main():
    ws_url = os.environ["BACKEND_URL"].replace("https://", "wss://") + "/ws/stream"
    async with websockets.connect(ws_url, extra_headers={"Origin": os.environ["FRONTEND_URL"]}) as ws:
        frame = json.loads(await ws.recv())
        print("First frame:", frame["run_id"], frame["seq"], frame["trust"]["model_version"])
        await ws.send(json.dumps({"op": "ping", "reply": True}))
        print("Pong reply:", await ws.recv())

asyncio.run(main())
PY
```

### Live Integration Walkthrough Checklist
1. Open `$FRONTEND_URL` cleanly after Render has been idle >15 min → verify cold-start `"Backend waking up"` state clears once `/health` returns `200`, `Replay` badge displays, and `wss://.../ws/stream` connects.
2. **Guided Demo**: confirm normal replay (`dataset16`), trigger **Acoustic Noise** fault (severity `1.0`) → `acoustic` weight drops to `0.0` (`recovery_phase=failed`), add a second fault (`Drop Vibration`) → `TrustEnvelopeCard` & `AbstainReasonCard` show abstention (`failed sensor`), clear/click **Reconnect** → phase progresses `failed -> probation (5 windows) -> restoring (0.25..1.0) -> healthy` with measured `latency_ms`.
3. Open `/signals`, `/failures`, `/bench`, and reload each directly (`F5`) to confirm Vercel SPA routing returns `200` and `/bench` renders `E1`–`E7` from `/api/experiments`.
