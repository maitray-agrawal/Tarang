# Exploratory Testing Charters (D4-QA Addendum — Item F)

Time-boxed adversarial & resilience charters executed against `backend/` and `frontend/` on `main`.
All issues uncovered are logged in `.brain/TODO.md > Defects` with Severity, Repro, and Owner.

---

## Charter 1 — "What if the data is missing or corrupt?"
- **Scope**: `DatasetFrameSource`, `resolve_dataset_dir`, `build_default_health_provider`, `/api/runs`, `CommandCenter` error fallback.
- **What we tried**:
  1. Booted `create_app(TARANG_ENV="prod", REPLAY_SOURCE="dataset", DATA_DIR=<empty_dir>)` (`tests/chaos/test_demo_premortem.py`).
  2. Replaced `model_store/signal_dna.joblib` with corrupt bytes `"NOT A VALID JOBLIB PAYLOAD"`.
  3. Tested path traversal in `DATA_DIR` / `MODEL_DIR` (`../evil_store`).
- **What we found**:
  - `/health` stays up (`200`), `/api/runs` fails closed cleanly with `503 replay_source_unavailable` (never silent `DevFrameSource` fallback in `prod`).
  - Corrupt `signal_dna.joblib` logs a warning and falls back gracefully to `AvailabilityOnlyHealthProvider` (`model_loaded=false`).
  - **Defect candidate (Low)**: If `features_imi_vm20i.parquet` exists cleanly but has corrupt schema/missing required column `label`, `DatasetFrameSource.__init__` raises `KeyError` at startup rather than skipping corrupt rows.

## Charter 2 — "What if every modality fails?"
- **Scope**: `POST /api/failures`, `SignalDNAHealthProvider`, `AvailabilityOnlyHealthProvider`, `FusionDonut`, `AbstainReasonCard`.
- **What we tried**:
  - Injected simultaneous `dropout` faults (`severity=1.0`) across `vibration`, `acoustic`, and `power` via `POST /api/failures` (`tests/chaos/test_demo_premortem.py`).
- **What we found**:
  - All 3 physical sensors transition to `MISSING` with `reliability=0.0` and `weight=0.0`; `MTConnect` remains `0%` context. Zero divide-by-zero errors.
  - `TrustEnvelope` reports `observed_count=0` and `abstained=True`; plain-language status sentence states `"no physical sensors remain observed ... prediction withheld"`.

## Charter 3 — "What if the user clicks everything quickly?"
- **Scope**: Rapid `ReplayControlsBar` / `GuidedDemoPanel` / `/api/replay/*` / `/api/failures` concurrency.
- **What we tried**:
  - Fired 30 concurrent `POST /api/replay/start`, `seek`, and `/api/failures` calls against one `X-Session-ID` (`tests/chaos/test_state_and_race.py`).
  - Audited client UI locking (`guidedBusy` in `TarangContext`, `busy` in `FailureLab`).
- **What we found**:
  - Per-IP `30/min` rate limiter (`429`) can be tripped by an enthusiastic judge rapid-clicking Play/Pause/Seek + Guided Inject `>30` times inside 60 seconds behind a shared conference Wi-Fi NAT IP (**Defect logged: Medium** — shared venue NAT IP shares one `30/min` bucket!).
  - `DatasetFrameSource` lacks an internal `threading.Lock` on `_active_run_id` / `_seq` if two requests share one `session_id` (**Defect logged: Low**).

## Charter 4 — "What if the browser is Safari/Firefox/mobile/slow network/offline?"
- **Scope**: Responsive CSS (`tokens.css`, `Layout.tsx`), WebSocket fallback (`useStream.ts`), `390px` viewport, cold-start & offline banners.
- **What we tried**:
  - Tested `390px` viewport, simulated `>1.8s` backend cold-start (`backend-waking-banner`), browser `offline` event (`offline-banner`), and WS close -> 2s HTTP `/api/trust/latest` polling (`CommandCenter.test.tsx`, `CommandCenterExperience.test.tsx`).
  - Audited SVG fallback + lazy-loaded `plotly.js-dist-min` (`vite build`).
- **What we found**:
  - `< 640px` cleanly switches to read-only mobile mode with collapsible sidebar drawer (`Menu`).
  - Initial JS entry bundle stays `~117.83 kB` gzipped; Plotly (`1.43 MB` gzipped) lazy-loads only when mounting `SignalChart` in browser environments (with zero-dependency SVG fallback if dynamic load fails).

## Charter 5 — "What if the projector has low contrast?"
- **Scope**: Palette tokens, badges, charts, waveforms, `axe-core` audit.
- **What we tried**:
  - Ran `axe-core` across `normal`, `failed`, and `abstained` Command Center states (`CommandCenterExperience.test.tsx`).
  - Inspected non-color redundant cues (diagonal hatch on `.bg-abstained-hatch`, `DiamondIcon` for inferred, `CheckCircleIcon` for observed, dashed strokes for Ghost/MTConnect, dark `#991B1B`/`#0A5C5B`/`#9A3412` chip text).
- **What we found**:
  - Zero `serious` or `critical` `axe-core` violations across all 3 operational states; chart data is inspectable via high-contrast `"View Data Table"`.

## Charter 6 — "What if the judge opens two tabs?"
- **Scope**: Session isolation (`resolve_session_id`, `tarang_session` cookie, `SessionReplayManager`).
- **What we tried**:
  - Simulated two independent visitors with separate cookie jars switching runs and injecting faults simultaneously (`test_security_hardening.py`, `test_demo_premortem.py`).
- **What we found**:
  - Independent HTTP clients (two judges or normal + incognito window) get completely isolated `tarang_session` cookies and `SessionReplayManager` cursors/faults.
  - **Finding (Defect logged: Low)**: Two tabs opened in the *same browser session* share the HTTP-only `tarang_session` cookie unless frontend explicitly sends an in-memory per-tab `X-Session-ID` header (and even then cookie/header parity matters for `WebSocket` constructors since browser `WebSocket` API cannot set custom headers like `X-Session-ID`!).
