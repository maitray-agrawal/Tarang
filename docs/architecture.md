# TARANG — System Architecture

> *"When Sensors Fail, Intelligence Continues."*

TARANG is a reliability-conditioned multimodal sensor fusion and trustworthy abstention system built for industrial CNC spindle & tool monitoring (`IMI_VM20I`). Every frame delivered to the browser originates from recorded CNC runs replayed via FastAPI (`/ws/stream`), inspected by Signal DNA per-sensor diagnostics, fused dynamically over healthy modalities, gated against a recovery state machine, and annotated with honest confidence/abstention reasons.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    DS["Dataset Window Source<br/>(backend/demo_data + features parquet)"] -->|"1.0s window / 0.5s or natural hop"| FB{"Fault Bank Lookup<br/>(8 presets, 0.5 & 1.0)"}
    FB -->|"Raw-level corrupted 147 features + 32-pt signals"| SDNA["SignalDNA Health Provider<br/>(n_jobs=1 RF + rule bounds)"]
    SDNA -->|"Reliability r_m in [0,1], failure_type, drift z"| REC["Recovery State Machine<br/>FAILED -> PROBATION(N=5) -> RESTORING(0.25..1.0) -> HEALTHY"]
    REC -->|"Effective multiplier x health gating"| INF["InferenceService<br/>(NumPy ensemble or availability-only fallback pre-freeze)"]
    INF -->|"Dynamic weights w_m, confidence, abstain_reason"| API["FastAPI REST + /ws/stream<br/>(per-session isolation, RLock, origin/XFF guard)"]
    API -->|"WebSocket frames / REST snapshots"| UI["React 19 + Vite UI<br/>(Command Center, Signals & Fusion, Failure Lab, Research Bench)"]
    UI -.->|"Backend unreachable >10s"| OFF["Offline Recorded Fallback<br/>(frontend/public/demo-recording.json)"]
```

---

## 2. Backend Design (`backend/app/`)

1. **Replay & Concurrency (`services/replay.py`, `services/dataset_source.py`, `core/session.py`)**:
   - `SessionReplayManager` isolates replay cursors, active faults, and recovery trackers per browser tab (`X-Session-ID` / `session_id` query param) so concurrent visitors never corrupt each other's run or fault state (`DEFECT-09`).
   - `DatasetFrameSource` reads real recorded CNC machining runs (`dataset1..3`, `dataset16..19`, `dataset26..27` in DEV; `dataset4/5` sealed out of runtime/tuning) and emits variable `next_hop_s` intervals (`0.5s` uniform on `dataset3`; `0.5s–4.5s` irregular natural hops on `dataset16`) scaled linearly by playback speed (`1x / 2x / 4x`).
   - Any mutation (`POST/DELETE /api/failures`, `POST /api/recovery/reconnect`) and any new `/ws/stream` connection triggers `refresh_current_frame()` immediately (`DEFECT-07`), and switching back to a clean run resets residual recovery states for healthy modalities (`DEFECT-13`).

2. **Signal DNA & Recovery (`sensor_intelligence/signal_dna.py`, `sensor_intelligence/recovery.py`)**:
   - Evaluates per-modality telemetry using lightweight domain indicators (`missing_ratio`, `sample_jitter_s`, `clip_ratio`, `noise_floor_shift`, `drift_mean_z`, `drift_slope_z`, `ks_stat`, `natural_gap_flag`) plus `signal_dna.joblib` (`n_jobs=1`, `threadpool_limits(1)`).
   - Physical modalities (`vibration`, `acoustic`, `power`) carry fusion weight; `mtconnect` context feeds spindle/feed metadata without physical fusion weight (`weight = 0.0`).
   - Reconnection triggers `RecoveryStateMachine`: `FAILED -> PROBATION` (`5` consecutive clean windows with `reliability >= 0.55`, `failure_type == "none"`, `|drift_mean_z| <= 2.5`, `|drift_slope_z| <= 2.5`) -> `RESTORING` (`0.25 -> 0.50 -> 0.75 -> 1.00`) -> `HEALTHY` with measured recovery `latency_ms`. Any degradation or drift rolls back immediately to `FAILED` (`0/9` false restores in `E7`).

3. **Torch-Free Inference (`services/inference.py`, `models/fusion/numpy_runtime.py`)**:
   - Uses `NumpyTarangEnsemble` when `MODEL_DIR/current` is promoted (NumPy-only, zero `torch` in runtime container; `max_abs_diff <= 5.17e-08` vs PyTorch training ensemble).
   - Before outer-test freeze signoff, `InferenceService` automatically runs in **availability-only fallback** (`tarang-dataset-availability-only`), keeping live Signal DNA reliability, dynamic fusion weight zeroing, and recovery transitions active while transparently abstaining on fault classification rather than fabricating predictions.

---

## 3. Frontend Architecture (`frontend/src/`)

- **4 Routes (`frontend/src/App.tsx`)**: `/` (Command Center), `/signals` (Signals & Fusion), `/failures` (Failure Lab), and `/bench` (Research Bench). Wrapped in `AppErrorBoundary` (`DEFECT-15`).
- **Transport Resilience (`hooks/useStream.ts`, `api/client.ts`)**: Connects `wss://.../ws/stream` (derived from `VITE_API_BASE_URL` in production; `localhost` refused in `PROD`), falls back to REST polling (`/api/replay/current`) on socket drop, surfaces cold-start `"Backend waking up"` after `1.8s`, and switches to strictly validated `/demo-recording.json` (`recording: true`) only if the backend remains unreachable after `10s`.
- **Single Wall-Clock Synchronization (`context/TarangContext.tsx`)**: Displays source time (`t=...`), wall elapsed timer (`MM:SS`), real observed WS frame cadence (`FPS`), irregular source gap chip (`Gap +...s`), `End of Run` pause gate when `Loop: Off`, and atomic `Seek`.
