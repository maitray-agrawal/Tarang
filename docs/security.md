# TARANG — Security Architecture & Hardening Controls

TARANG treats telemetry APIs, WebSocket streams, and demo controls as untrusted Internet-facing attack surfaces suitable for public hackathon deployment on Render + Vercel.

## 1. API & Network Hardening (`backend/app/core/security.py`, `backend/app/main.py`)

- **Strict Production Origin & CSWSH Defense (`DEFECT-14`)**:
  - In `TARANG_ENV=prod`, HTTP CORS requires explicit origin allowlisting (`CORS_ORIGINS`; wildcard `*` raises startup `ValueError` in `Settings`).
  - Because `CORSMiddleware` ignores WebSocket upgrade frames, `/ws/stream` explicitly validates the handshake `Origin` header against `settings.cors_origins_list` in `prod` and rejects unauthorized origins with code `1008`.
- **Proxy-Safe Client Identification (`DEFECT-14`)**:
  - `get_client_ip()` inspects the rightmost hop (`hops[-1]`) of `X-Forwarded-For` rather than the client-spoofable leftmost hop `[0]`, preventing callers from forging per-IP limits.
- **Session-Aware Mutation Rate Limiting (`DEFECT-08`)**:
  - Mutating HTTP routes default to `120 requests/min` keyed on `(session_id + client_ip)`, tolerating shared campus/conference NATs while blocking abuse.
- **Strict Query & Payload Boundaries**:
  - Unknown query parameters return `422 Unprocessable Entity` via `no_extra_query`; only benign analytics params (`utm_*` e.g. `utm_source`) are permitted cleanly so referrer tracking never breaks `/health`, `/api/machines`, or `/api/runs`.
  - JSON request bodies use Pydantic `ConfigDict(extra="forbid")`, `16 KB` HTTP payload caps, and regex-validated identifiers (`RUN_ID_PATTERN`).
- **Docs & Exception Hygiene**: `TARANG_ENV=prod` disables `/docs`, `/redoc`, and `/openapi.json`; HTTP error handlers emit generic structured messages with `request_id` without exposing stack traces or filesystem paths.

## 2. WebSocket & Concurrency Controls

- Per-IP connection quota (`WS_MAX_PER_IP = 3`), binary frame rejection (`1003`), inbound text size limit (`1 KB`, close code `1009`), slow-consumer frame drop on write timeout, and `threading.RLock` + `SessionReplayManager` isolation across tabs (`DEFECT-09`).

## 3. Frontend & Container Security

- Pure React JSX rendering (`0` `dangerouslySetInnerHTML`, `0` `eval`/`new Function`), `0` persistent auth/storage leakage, CSP/HSTS/nosniff/X-Frame-Options security headers, strict `/demo-recording.json` schema validation + `AppErrorBoundary` (`DEFECT-15`), CSV formula neutralization, and non-root container execution (`appuser` in `backend/Dockerfile`).

## 4. Verification Baseline (2026-12-04)

- `pip-audit -r backend/requirements-runtime.txt`: `0` vulnerabilities.
- `bandit -r backend/app -ll`: `0` Medium/High issues (`8,009` LOC scanned, `0` `#nosec`).
- `npm audit`: `0` vulnerabilities across `298` dependencies.
- `pytest tests/security tests/chaos`: `55` passed (including `DEFECT-13` & `DEFECT-14` regression suites).
