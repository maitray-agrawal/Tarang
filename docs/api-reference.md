# TARANG API Reference (`v0.1.0`)

Production backend runs on FastAPI + Uvicorn (`--workers 1`) with session-isolated state (`SessionReplayManager`, LRU cap `8` sessions, `300 s` idle TTL).

---

## Core & Metadata Endpoints

| Method & Path | Query / Body | Description |
|---|---|---|
| `GET /health` | *(none)* | Lightweight container health check returning `{"status":"ok","version":"0.1.0","model_loaded":true}`. |
| `GET /version` | *(none)* | Returns `{"version","git_sha","build_time","model_version","reconstruction_method"}` for deployment verification. |
| `GET /api/machines` | *(none)* | Lists active CNC machine context snapshots (`id`, `spindle_rpm`, `feed_mm_min`, `tool`). |
| `GET /api/runs` | *(none)* | Lists DEV replay runs (`dataset16`, `dataset17`, `dataset3`) with label summaries. |

## Replay Control & WebSocket Stream

| Method & Path | Payload / Query | Description |
|---|---|---|
| `POST /api/replay/start` | `{"run_id": "...", "speed": 1.0, "loop": true}` | Switches active run for this `X-Session-ID`, resets recovery trackers and Ghost history buffers, and restarts at `seq=0`. |
| `POST /api/replay/pause` | *(none)* | Pauses replay advancement cleanly. |
| `POST /api/replay/resume` | *(none)* | Resumes replay advancement. |
| `POST /api/replay/seek` | `?seq=<int>` or `{"seq": <int>}` | Seeks atomically within current run bounds and pushes refreshed state. |
| `POST /api/replay/speed` | `{"speed": 0.25..8.0}` | Updates replay playback speed without resetting cursor `seq`. |
| `POST /api/replay/loop` | `{"loop": bool}` | Toggles wrap-around looping cleanly. |
| `GET /api/replay/current` | *(none)* | Returns full current `StreamFrame` (`observed`, `modalities`, `trust`, `signals`, `ghost`, `reconstruction_reveal`, `events`). |
| `WS /ws/stream?session_id=<id>` | JSON ping `{"op":"ping","reply":true}` | Real-time timestamp-paced stream frames (`next_hop_s / speed`). Enforces `Origin` validation in `TARANG_ENV=prod`. |

## Sensor Health, Faults, Reconstruction & Recovery

| Method & Path | Payload / Query | Description |
|---|---|---|
| `GET /api/sensors/health` | *(none)* | Per-modality `ModalityStatus` (`availability`, `reliability`, `failure_type`, `recovery_phase`, `provenance`, `weight`). |
| `GET /api/fusion/weights` | *(none)* | Current normalized physical modality weights (`MTConnect = 0.0`) + sliding trajectory history. |
| `GET /api/trust/latest` | *(none)* | Current `TrustEnvelope` (`confidence`, `uncertainty`, `abstained`, `abstain_reason`, `model_version`). |
| `POST /api/failures` | `{"modality","type","severity":0.5\|1.0,...}` | Injects a precomputed scenario from `fault_bank.parquet` into the session (`MTConnect` returns `422`). |
| `DELETE /api/failures/{fault_id}` | *(none)* | Removes active session fault, resetting healthy state cleanly and triggering reveal if applicable. |
| `POST /api/recovery/reconnect` | `{"modality":"vibration"\|"acoustic"\|"power"}` | Clears modality faults and initiates `FAILED -> PROBATION (N=5) -> RESTORING (0.25..1.0) -> HEALTHY`. |
| `GET /api/recovery/status` | *(none)* | Returns per-modality `recovery_phase`, `ghost_error` (`nRMSE`), and measured `latency_ms` once `HEALTHY`. |
| `GET /api/reconstruction/latest` | *(none)* | Returns `{observed, inferred, method, conformal_target_coverage, active_ghost, modalities_meta, reveals}` (`observed=false` whenever Ghost v2 estimate is active). |
| `GET /api/experiments` | *(none)* | Lists stored DEV `E1`–`E7` `ExperimentResult` benchmarks with random nulls. |
| `GET /api/experiments/{id}` | `E1`–`E7` | Returns single stored `ExperimentResult` artifact. |
| `GET /api/events` | `?limit=1..200` | Returns recent system, fault, abstention, recovery, and `reconstruction_reveal` events. |

---

## Security & Session Invariants

- **Session Isolation & Rate Limiting:** Mutating requests are rate-limited by `(session_id + IP)` at `120 requests/min` (`MUTATION_RATE_LIMIT_PER_MIN=120`) with a `16 KB` body limit (`413`).
- **Query Hygiene:** Unknown query parameters return `422` (`extra="forbid"`), while bounded benign referral params (`utm_*`, `fbclid`, `gclid`) are permitted on `GET`/`HEAD`.
- **Observed vs. Inferred Enforcement:** Pydantic `@model_validator` rules on both `GhostStatus` and `StreamFrame` reject any payload that sets `observed=true` while `inferred=true`.
- **Production Hardening (`TARANG_ENV=prod`):** `/docs`, `/redoc`, and `/openapi.json` are disabled (`404`); `DevFrameSource` refuses startup; CORS rejects wildcard `*`.
