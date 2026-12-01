# TARANG Frontend Handoff & Contract Mapping (P04)

> **Status**: Ready for `frontend-eng` (`D1-FRONTEND` unheld).  
> **Inputs**: `.brain/DESIGN.md`, `.brain/CONTRACTS.md`, `frontend/design-export/`, `backend/app/schemas/*`, `frontend/src/api/{types,client}.ts`.  
> **Scope Rule**: Frozen v1 contracts (`backend/app/schemas/*` and `frontend/src/api/types.ts`) MUST NOT be modified in frontend tasks.

---

## 1. Authoritative Reference Files

- **Visual Spec & Caveats**: `.brain/DESIGN.md`
- **Exported Stitch Artifacts**: `frontend/design-export/`
  - `manifest.json` — screen IDs, canvas dimensions, file checksums
  - `design-system.json` & `DESIGN_SYSTEM.md` — Stitch design system `17579136895839354771`
  - `screens/*.html` & `screens/*.png` — 8 extracted Stitch screens (plus `.rendered-1440.png` for Screens `07` and `08`)
- **Locked TypeScript Contracts**: `frontend/src/api/types.ts`
- **Typed Fetch Client (v1 starter)**: `frontend/src/api/client.ts` (`getHealth`, `getSensorsHealth`, `getTrustLatest`, `postFailure`, `reconnect`, `getExperiments`)

---

## 2. API & WebSocket Endpoints Inventory

### 2.1 Existing Methods in `frontend/src/api/client.ts`

| Client Function | Method & Path | Response / Body Type (`types.ts`) | Used By |
|---|---|---|---|
| `getHealth()` | `GET /health` | `HealthResponse` (`status`, `version`, `model_loaded`) | Global header engine status, health banner |
| `getSensorsHealth()` | `GET /api/sensors/health` | `ModalityStatus[]` | Command Center KPI + Sensor Health list (polling fallback) |
| `getTrustLatest()` | `GET /api/trust/latest` | `TrustEnvelope` | Command Center Trust Envelope card, WS disconnect fallback poll (`2000 ms`) |
| `postFailure(spec)` | `POST /api/failures` | Body: `FaultSpec` → `FaultCreatedResponse` (`fault_id`) | Failure Lab `Run`, Command Center Quick Injection |
| `reconnect(modality)` | `POST /api/recovery/reconnect` | Body: `ReconnectRequest` → `ReconnectResponse` | Failure Lab & Sensor Health `"Reconnect"` trigger |
| `getExperiments()` | `GET /api/experiments` | `ExperimentResult[]` | Research Bench (`E1–E7` suite) |

### 2.2 Contract Endpoints in `.brain/CONTRACTS.md` to Add to `frontend/src/api/client.ts`

> `frontend-eng` may extend `frontend/src/api/client.ts` with the functions below without modifying `frontend/src/api/types.ts`. Keep any helper response shapes local to `client.ts` (do not alter frozen types).

| Endpoint | Purpose | Consumer Component(s) |
|---|---|---|
| `GET /api/machines` | Populate machine selector (`CNC MILL / VM20i`) | Top Header Bar (`Layout.tsx`) |
| `GET /api/runs` | List replayable machining runs + labels | Top Header / Failure Lab run picker |
| `POST /api/replay/start` | Start/restart replay (`{ run_id, speed }`) | Replay playback controls |
| `POST /api/replay/pause` · `/resume` · `/seek` | Pause, resume, or seek `{ seq }` | Replay timeline scrubber |
| `GET /api/fusion/weights` | Fetch current weights + recent history | `ModalityNegotiationMap` / `FusionContributionCard` |
| `GET /api/trust/{window_id}` | Fetch `TrustEnvelope` (+ evidence) for a selected window | `TrustDrawer` history inspection |
| `DELETE /api/failures/{fault_id}` | Clear an injected fault (`Clear` button) | `FaultInjectionBuilder` |
| `GET /api/recovery/status` | Poll `RecoveryStatusItem[]` (`phase` + `ghost_error`) | `RecoveryHandshakeStepper`, `GhostChannelPanel` error slot |
| `POST /api/whatif/run` | Run `{ faults: FaultSpec[], run_id }` scenario vs baselines | `QuickWhatIfCard`, `FailureLab` comparison table |
| `GET /api/experiments/{id}` | Fetch single `ExperimentResult` by experiment ID (`E1..E7`) | `ResearchBench` selector detail |
| `GET /api/events?limit=50` | Fetch recent `SystemEvent[]` | `RecentReplayEventsCard` (`REPLAY LOG`) |
| `WS /ws/stream` | Primary real-time frame stream (`StreamFrame`); client heartbeat `{"op":"ping"}`; fallback to polling `/api/trust/latest` + `/api/sensors/health` every `2000 ms` on disconnect | All streaming views (`CommandCenter`, `SignalsFusion`, `FailureLab`, `TrustDrawer`) |

---

## 3. Component-to-Contract Data Mapping

### 3.1 Global Shell (`Layout.tsx`) & Header

| Component / Slot | Contract Source | Rendering & Semantic Rule |
|---|---|---|
| Machine Selector (`CNC MILL / VM20i`) | `GET /api/machines` + `StreamFrame.machine.id` | Never hardcode fixed machine metrics; updates replay machine context |
| Origin Badge (`REPLAY`) | `StreamFrame.source`, `StreamFrame.data_origin`, `TrustEnvelope.data_origin` | Render amber **`REPLAY`** pill whenever `'replay'`; render `'Live'` ONLY if backend explicitly emits `'live'`. **Fix Screen 2 HTML copy (`"Live physical telemetry..."` -> `"Replay physical telemetry..."`)** |
| Context Pill (`Context: MTConnect Stream Active`) | `StreamFrame.modalities.find(m => m.modality === 'mtconnect')` + `StreamFrame.machine` | Label strictly as contextual metadata, never physical sensor health |
| Health / Model Chip | `GET /health` → `version`, `model_loaded` + `TrustEnvelope.model_version` | Show `model_loaded ? 'Engine Ready' : 'Model Unloaded (Stub)'` cleanly |
| Notification Bell | Count of `StreamFrame.events` where `level === 'warn' \| 'error'` | Opens/scrolls to `RecentReplayEventsCard` |

### 3.2 Command Center (`/`)

| Stitch Component | Bound Fields (`types.ts`) | Derived UI State & Guardrails |
|---|---|---|
| **Machine Context Row** (`Spindle`, `Feed`, `Tool`) | `StreamFrame.machine.{spindle_rpm, feed_mm_min, tool}` | Display units (`RPM`, `mm/min`, tool string) from frame; dash `--` while loading |
| **KPI 1 — Machine State** | `TrustEnvelope.state`, `TrustEnvelope.abstained` | If `abstained === true`, override card to high-contrast **`ABSTAINED`** badge (`Insufficient Evidence`). Otherwise map `'normal' | 'abnormal' | 'defective_tool'` |
| **KPI 2 — Calibrated Confidence** | `TrustEnvelope.confidence` (`0.0–1.0`) | Display `(confidence * 100).toFixed(1) + '%'` (max calibrated class probability). **Keep visually separate from Uncertainty** |
| **KPI 3 — Ensemble Uncertainty** | `TrustEnvelope.uncertainty` (`0.0–1.0`) | Display `uncertainty.toFixed(2)` (`Low ≤ 0.30`, `Moderate 0.30–0.50`, `High > 0.50`) + `info` tooltip defining normalized ensemble entropy |
| **KPI 4 — Active Modalities** | `StreamFrame.modalities` filtered to `['vibration', 'acoustic', 'power']` | Count items with `availability === 'observed'`. Never count `'mtconnect'` as a physical sensor |
| **KPI 5 — Data Status & Last Event** | `TrustEnvelope.{observed_count, inferred_count}` + `StreamFrame.events[0]` | Show Teal Check + `Observed: N` and Amber Diamond `◇` + `Inferred: M`, plus latest `ts` & `message` |
| **Multi-Modal Signal Stream** | `StreamFrame.signals` (`Record<string, number[]>`) + `modalities` + active faults | Plot 4 tracks (`vibration` teal, `acoustic` amber, `power` blue [`W`], `mtconnect` grey dashed). Shade windows where `availability !== 'observed'` or fault active |
| **Sensor Health & Degradation** | `StreamFrame.modalities` (`ModalityStatus[]`) | Render **responsive flex/grid rows** (NOT `<table>`). Map `availability` + `recovery_phase` to chip (`OK`/`DEGRADED`/`FAILED`/`RECOVERING`/`UNAVAILABLE`), show `reliability` bar (`0–100%`), `provenance` (`Observed` vs `◇ Inferred`), `failure_type`, and `Reconnect` action when `'failed'` |
| **Fusion Contribution Donut** | Physical `ModalityStatus.weight` (`0.0–1.0`) | Sum physical modality weights to `100%`; tint Amber + hatch/tag if `provenance === 'inferred'`. Render `mtconnect` note (`0% — Context only`) outside physical donut |
| **Trust Envelope Card** | `StreamFrame.trust` (`TrustEnvelope`) | Summary of `state`, separate `confidence` vs `uncertainty`, `observed_count`/`inferred_count`, `abstained` + `abstain_reason`, and button opening `TrustDrawer` |
| **Recent Replay Events** (`REPLAY LOG`) | `StreamFrame.events` + `GET /api/events?limit=50` | Sub-label strictly **`REPLAY LOG`**. Badge `level` (`info`/`warn`/`error`) & `kind` (`failure`/`recovery`/`abstain`/`info`) |
| **Quick What-If Panel** | Action → `postFailure(FaultSpec)` or `POST /api/whatif/run` | Trigger quick single/dual fault presets or navigate to `/failure-lab` |

### 3.3 Signals & Fusion (`/signals-fusion`)

| Stitch Component | Bound Fields (`types.ts`) | Notes & Constraints |
|---|---|---|
| **Signal DNA Cards (4 top cards)** | `StreamFrame.modalities` (3 physical + 1 `mtconnect` dashed context card) + `StreamFrame.signals[modality]` | Show `reliability`, `failure_type` chip, sparkline from `signals[modality]`. **Important**: sub-metrics like RMS/Noise/Drift indicators either compute client-side window statistics from `signals[modality]` or badge `'Window Stats (Client)'` — never hardcode static numbers |
| **Modality Negotiation Map** | Rolling client buffer of `ModalityStatus.weight` over `StreamFrame.seq`/`ts` + `GET /api/fusion/weights` | Stacked area chart over time (`100%` sum) annotated by `SystemEvent` failure/recovery markers |
| **Ghost Channel Panel** | `StreamFrame.ghost` (`GhostStatus`), `TrustEnvelope.{observed_count, inferred_count}`, `RecoveryStatusItem.ghost_error` | Show `Observed` vs `Inferred (◇ Ghost Channel)` split, Ghost `uncertainty` envelope, and **reserved `Probation Gate` slot** displaying `ghost_error` once `GET /api/recovery/status` returns a non-null float after reconnect (otherwise `"Awaiting physical sensor restoration"` — never fabricate error values) |
| **Waveform & Spectrum Tabs** | `StreamFrame.signals[modality]` | Waveform plots raw buffer samples; Spectrum tab applies client FFT/magnitude bins on `signals[modality]` with axis units labeled cleanly |

### 3.4 Failure Lab (`/failure-lab`)

| Stitch Component | Bound Fields (`types.ts`) | Notes & Constraints |
|---|---|---|
| **Fault Injection Builder** | `FaultSpec`: `modality`, `type`, `severity`, `start_s`, `duration_s`, `seed` → `postFailure()` / `DELETE /api/failures/{fault_id}` | **Target modality pills strictly `vibration | acoustic | power`** (`mtconnect` disabled/excluded with caption: *"MTConnect provides contextual machine metadata, not a physical sensor signal."*). Core 6 fault pills (`dropout`, `noise`, `drift`, `saturation`, `flatline`, `stale`) + optional advanced (`intermittent`, `contradiction`). Actions cleanly labelled **`Run`** and **`Clear`** |
| **Multi-Track Replay Timeline** | `StreamFrame.signals`, `modalities`, `trust.abstained`, active faults | Displays 3 physical tracks + 4th `MTConnect (Context)` track. **`Abstained` & `Restoring` legend pills sit cleanly ABOVE x-axis ticks** (`T-06m`…`T-0s`) |
| **Recovery Handshake Stepper** | `ModalityStatus.recovery_phase`, `RecoveryStatusItem.{recovery_phase, ghost_error}`, `reconnect(modality)` | 4 stages: `Failed` -> `Probation` -> `Restoring` -> `Healthy`. Note: frozen schemas expose `recovery_phase`, `failure_type`, `reliability`, and `ghost_error` rather than per-check boolean flags; derive check indicator status from `failure_type` (`'none'` vs active fault) & `recovery_phase`, and display `ghost_error` cleanly once populated |
| **TARANG vs Baselines Comparison** | `POST /api/whatif/run` (scenario comparison) or `GET /api/experiments` fallback | Columns: `Method`, `Macro-F1`, `ECE`, `Coverage`, `Epistemic Guard Action`. Must display `loading` / `not yet executed` state until scenario run completes; zero hardcoded benchmark metrics |

### 3.5 Research Bench (`/research-bench`)

| Stitch Component | Bound Fields (`types.ts`) | Notes & Constraints |
|---|---|---|
| **Experiment Selector (`E1–E7`)** | `ExperimentResult.{id, name, seeds, config_hash, created_at}` via `GET /api/experiments` | Clicking `E1–E7` switches active `ExperimentResult` (optionally fetches `GET /api/experiments/{id}`). Must display config hash + seed count |
| **Results Comparison Table** | `ExperimentResult.rows` (`ExperimentRow[]`) | All 8 columns visible at `1440px` without horizontal scroll (`Method`, `Macro-F1`, `PR-AUC`, `ECE`, `Brier`, `Coverage`, `Selective Risk`, `Retention`, rendered as `mean.toFixed(2) ± std.toFixed(2)`). Method label compact: `TARANG (Proposed)` + `info` tooltip (no inline subtitle wrapping row height) |
| **Risk-vs-Coverage Chart** | `ExperimentResult.risk_coverage` (`RiskCoverageCurve[]`) | Plots `[coverage, risk]` tuples directly from artifact JSON; marks active operating point |
| **Ablation Analysis Chart** | Cross-experiment or `ExperimentResult.rows` comparison (`macro_f1`, `ece`) | Compares `B1..B4` vs `proposed` directly from stored `rows` |
| **Calibration Reliability Diagram** | **Contract Gap / Reserved Slot** | **Important**: Frozen `ExperimentResult` v1 does NOT include reliability-bin coordinates (`(conf_bin, acc_bin)`). Do NOT fabricate fake curve points. Display summary scalar `ECE (mean ± std)` from `rows` and render a clean empty/reserved placeholder (*"Reliability bins plot requires binned calibration array in experiment artifact"*) until backend artifact schema is extended by Brain if needed |
| **Artifact Footer** | `config_hash`, `seeds`, `created_at` | Required caption: `"Generated from stored experiment artifacts; config hash and seeds shown."` |

### 3.6 Trust Envelope Drawer (`TrustDrawer.tsx`)

| Drawer Section | Bound Fields (`types.ts`) | Notes & Constraints |
|---|---|---|
| Header & Provenance Strip | `StreamFrame.window_id`, `TrustEnvelope.model_version`, `TrustEnvelope.data_origin` | Note: `TrustEnvelope` alone lacks `window_id`; pass active/selected `StreamFrame` (or fetch `/api/trust/{window_id}`) into drawer state |
| Predicted Machine State | `TrustEnvelope.state`, `TrustEnvelope.abstained` | Teal pill (`normal`), amber (`abnormal`), red (`defective_tool`), or high-contrast **`ABSTAINED`** banner |
| Class Probabilities | `TrustEnvelope.probs` (`Record<MachineState, number>`) | 3 progress bars (`normal`, `abnormal`, `defective_tool`) formatted as `(p * 100).toFixed(1)% (0.xxx)` |
| Calibrated Confidence vs Ensemble Uncertainty | `TrustEnvelope.confidence`, `TrustEnvelope.uncertainty` | Two separate cards with one-line definitions; never imply they sum to `100%` |
| Abstain Decision & Reason | `TrustEnvelope.abstained`, `TrustEnvelope.abstain_reason` | Explicit `Abstained` / `Not Abstained` status + reason string when abstained |
| Modality Evidence & Fusion Weights | `StreamFrame.modalities` (`ModalityStatus[]`) + `TrustEnvelope.{observed_count, inferred_count}` | Stacked bar (`100%`) + list distinguishing `Observed` (teal check), `Inferred` (`◇ Ghost Channel`), and `MTConnect` (`0% · Context only`) |
| Drawer Layout Constraint | — | Use `fixed inset-y-0 right-0 w-[480px] h-screen flex flex-col` + **`flex-1 overflow-y-auto`** on drawer body so Evidence rows never clip (fixing Screen 08 Stitch HTML `h-[900px]` bug) |

---

## 4. Required Runtime States & `synthetic_dev` Rules

Every page component must explicitly handle these 5 states without silently substituting fake numbers:
1. **`loading`**: Skeleton placeholders preserving card geometry (`1px #E6E9EC`, `12px` radius).
2. **`empty`**: Explicit message (e.g., *"No replay stream active — start a run from the top bar"*, *"No stored experiment artifacts found for Research Bench"*).
3. **`error`**: High-contrast inline alert banner displaying HTTP/API error message from `request<T>` (`src/api/client.ts`) + `Retry` button; zero mocked fallback metrics masked as real data.
4. **`ws_disconnected` (Degraded Transport)**: Top bar badge flips smoothly from WS active to `Polling Fallback (2s)` while polling `/api/trust/latest` and `/api/sensors/health`.
5. **`synthetic_dev` Stubs (Day 1–2)**: When backend runs Day-1 `D1-BACKEND` stub fixtures (or `run_id` / payload carries `synthetic_dev`), display a visible banner pill **`SYNTHETIC_DEV FIXTURE — Not trained MSM run`** alongside the `REPLAY` badge.

---

## 5. `D1-FRONTEND` Starter Checklist (`frontend-eng`)

1. Create `frontend/src/styles/tokens.css` from `.brain/DESIGN.md §3.1` (normalizing Stitch `#f2fbff` cyan drift to `#F6F7F8` + `#E6E9EC`).
2. Build `frontend/src/components/Layout.tsx` (`240px` `#0B2A33` sidebar, `64px` top bar, `REPLAY` badge, route links for `/`, `/signals`, `/failures`, `/bench`, Trust Drawer portal trigger).
3. Implement `frontend/src/components/TrustDrawer.tsx` matching Screen `08` with scrollable `flex-1 overflow-y-auto` body.
4. Implement `frontend/src/pages/CommandCenter.tsx` covering Normal / Failed / Abstained / Recovering visual states using responsive flex/grid rows for `SensorHealthList` and verified `"Replay physical telemetry..."` copy on Failed state.
5. Add TypeScript unit/component tests (`frontend/src/pages/CommandCenter.test.tsx` covering all 4 states + `"Replay"` label check + `"ABSTAINED"` banner + `Observed` vs `Inferred` badges + empty/error states).
6. Extend `frontend/src/api/client.ts` with remaining `CONTRACTS.md` routes and `/ws/stream` hook with 2 s polling fallback. Do NOT edit `frontend/src/api/types.ts`.
7. Run verification inside `frontend/`: `npm run lint && npm run typecheck && npm test -- --run && npm run build`.
