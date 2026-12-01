# TARANG Build Manual — Antigravity + Stitch MCP + GitHub (main only)

Project: **TARANG (तरंग)** — "When Sensors Fail, Intelligence Continues." · SNH'26 AI-04 SenseFusion · AstraX
Merged from the COLDTRACE, MILLGUARD and TARANG drafts, the architecture response and your three Command Center mockups.

---

## 0. Read this first (reality checks)

1. **Build window.** SNH requires development to start on **1 Dec 2026**. You can do everything in section 3 now (accounts, tools, config, empty GitHub repo). Do **not** commit code before 1 Dec. `scripts/commit.sh` refuses to commit before 2026-12-01 IST as a safety net. Re-check the official SNH rules page for the submission deadline and what must be disclosed.
2. **GRAVITAS.** I searched and found no documentation for a skill called "GRAVITAS" (only game-wiki results), so I cannot tell you what it does. The kit therefore makes the Brain **read its SKILL.md and summarise it** (Prompt P0, step 2) instead of assuming. If you paste that SKILL.md to me, I will wire it into the role prompts precisely.
3. **Antigravity discovery paths (verified in Google docs).** Workspace customizations load from `AGENTS.md` / `GEMINI.md` at the repo root and the `.agents/` folder (`rules/`, `skills/<name>/SKILL.md`, `agents/<name>.md`, `workflows/` as slash commands). `.agent/` (singular) is still supported. MCP servers live in `~/.gemini/config/mcp_config.json`. The custom-agent file schema is the least documented part: if your version does not list `.agents/agents/*.md`, use the role prompts in section 6 instead; nothing else depends on them.
4. **Stitch MCP auth is flaky with API keys** (users report "Bad Request / connection closed"). Section 4 gives the official route and the community proxy fallback.
5. **Parallel agents share one working tree.** Because you want `main` only, git worktrees are not an option (a branch cannot be checked out twice). The kit instead uses **path ownership + a serialized commit script**. Violate ownership and agents will overwrite each other.
6. **Never pushed:** `.brain/`, `.agents/`, `AGENTS.md`, `GEMINI.md`, `.env*`, `mcp_config.json`, raw data, model artifacts. Enforced three ways: `.gitignore`, `commit.sh`, and a CI `guard` job that fails if any are tracked.

---

## 1. What is in this kit

```
tarang-kit/
├── MANUAL.md                  <- this file
└── repo/                      <- copy the CONTENTS of this into your project root
    ├── .gitignore             (pushed)
    ├── .github/workflows/ci.yml, cd.yml   (pushed)
    ├── .githooks/pre-push     (pushed)  main-only + fast verify before every push
    ├── scripts/               (pushed)  setup, verify, commit, ci-watch, smoke
    ├── AGENTS.md              (LOCAL)   agent protocol, ownership, work loop
    ├── .agents/agents/*.md    (LOCAL)   7 role agents: data, ml, backend, frontend, qa, devops, doctor
    ├── .agents/workflows/*.md (LOCAL)   slash commands: /boot /status /ship /heal /endsession
    └── .brain/                (LOCAL)   the reference files
        ├── OBJECTIVE.md  PRD.md  ARCHITECTURE.md  CONTRACTS.md  DESIGN.md
        ├── SUMMARY.md  TODO.md  LAST_OUTPUT.md
        ├── DEPLOYMENT.md  ERROR_PLAYBOOK.md
        └── design/ (your 3 mockups)
```

**The "brain" = AGENTS.md + .brain/**. Every agent reads OBJECTIVE → SUMMARY → TODO → LAST_OUTPUT at session start, and writes back to SUMMARY / TODO / LAST_OUTPUT at the end of each unit. `/heal` reads ERROR_PLAYBOOK + DEPLOYMENT + the newest CI log to fix errors by itself.

---

## 2. Agent team and parallelism

| Agent | Job | Owns |
|---|---|---|
| **Brain** (main Antigravity agent) | Plans, freezes contracts, assigns work, merges state, final README | `.brain/`, `docs/`, `README.md`, `backend/app/schemas/` |
| data-eng | Feasibility gate, ingestion, windows, features | `ingestion/`, `preprocessing/`, `scripts/data/` |
| ml-eng | Baselines, fusion, Signal DNA, Ghost Channel, calibration, recovery, experiments | `models/`, `sensor_intelligence/`, `ml/` |
| backend-eng | FastAPI, WebSocket replay, DB | `api/`, `core/`, `services/`, `repositories/` |
| frontend-eng | Stitch → React, bound to API | `frontend/` |
| qa-eng | Contract, leakage, metric, e2e tests; adversarial review | `tests/contracts`, `tests/leakage`, `tests/e2e` |
| devops-eng | CI/CD, Docker, deploy, smoke | `.github/`, Dockerfiles, compose, `scripts/` |
| doctor | Self-healing from logs | only files named in the failing log |

**Fan-out order.** Brain bootstraps alone (Phase 0) → contracts frozen → data/backend/frontend/devops/qa start together on Day 1 → ml-eng joins once features exist (Day 2) → qa-eng reviews continuously.

**Commit protocol (parallel but safe).** Every agent commits with
`scripts/commit.sh "feat(ml): reliability fusion" backend/app/models backend/tests/ml`
which (1) refuses any branch but `main`, (2) takes a lock so two agents never commit at once, (3) stages only the paths passed, (4) refuses forbidden files, (5) pushes to `main`, rebasing only if the push is rejected. Then `scripts/ci-watch.sh` blocks until CI is green or saves the failing log for `/heal`.

---

## 3. Before Dec 1 (allowed prep, zero code)

- [ ] GitHub: create an **empty** repo `tarang` (no README/license so history is yours). Install and log in: `gh auth login` (scopes: repo, workflow).
- [ ] Tools: Python 3.11, Node 20+, Docker, git, `gh`. On Windows use **WSL2 or Git Bash** (scripts are bash).
- [ ] Accounts: Vercel, Railway, Neon (Postgres), Google AI Studio/Stitch, Google Cloud project (for Stitch proxy option).
- [ ] Download the MSM dataset (Kaggle) and note its **size and licence**. Put it under `data/raw/` (gitignored). Do not start processing until Dec 1.
- [ ] Antigravity: install, sign in, confirm you can see **Customizations → Skills** and that **GRAVITAS** is listed. Note whether it is global (`~/.gemini/...`) or project-level.
- [ ] Stitch MCP connected (section 4) and tested with a throwaway prompt: "list my Stitch projects".
- [ ] Copy `tarang-kit/repo/*` (including dotfiles) into your empty project folder. Do **not** run git commit yet. Run `bash scripts/setup.sh` (creates `main`, installs hooks, no commits). Add the remote: `git remote add origin https://github.com/<you>/tarang.git`.
- [ ] GitHub → Settings → Secrets and variables → Actions. Add secrets `RAILWAY_TOKEN`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`; variables `RAILWAY_SERVICE`, `BACKEND_URL`, `FRONTEND_URL`. (Missing ones just skip the deploy step; CI stays green.) Do **not** enable branch protection that blocks direct pushes to main.
- [ ] Create the Vercel project and the Railway project/service (empty is fine) so tokens and IDs exist.

---

## 4. Stitch MCP in Antigravity

Config file (shared by Antigravity App, IDE and CLI): `~/.gemini/config/mcp_config.json`. It contains credentials: **never** put it in the repo.

**Option A — official (API key).** Create a key in Stitch → Settings → API keys, then add Stitch via Antigravity's *MCP servers → Manage → raw config* using the exact snippet from Google's Stitch MCP docs, with your key in the headers. If you get "Bad Request" or "connection closed", use Option B.

**Option B — stdio proxy with gcloud login (reported working by users; community package).**
```bash
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
gcloud services enable stitch.googleapis.com --project=YOUR_PROJECT_ID
```
```json
{
  "mcpServers": {
    "stitch": {
      "command": "npx",
      "args": ["-y", "@_davideast/stitch-mcp@latest", "proxy"],
      "env": {
        "STITCH_USE_SYSTEM_GCLOUD": "1",
        "GOOGLE_CLOUD_PROJECT": "YOUR_PROJECT_ID",
        "CI": "1",
        "DOTENV_CONFIG_QUIET": "true",
        "DOTENV_QUIET": "true",
        "NO_COLOR": "1"
      }
    }
  }
}
```
On Windows (non-WSL) use `"command": "npx.cmd"`. If you see `invalid character 'd'`, a `.env` file is printing dotenv logs: keep the quiet flags or move the `.env`. Restart Antigravity, then Customizations → Installed MCP Servers → Refresh.

**Fallback with zero MCP risk:** in Stitch, export the project (HTML, images, `design.md`) and drop it in `frontend/design-export/` for the frontend agent to read.

---
## 5. Dec 1 — first 30 minutes (exact sequence)

1. Open the project folder in Antigravity. Customizations → Rules/Skills: confirm `AGENTS.md` is picked up and GRAVITAS is visible.
2. Start **one** agent conversation (this is the Brain). Paste **P0**.
3. Wait for: scaffold committed, skeleton committed, **CI green on main**, GRAVITAS summary written, fan-out plan written into `.brain/TODO.md`.
4. Open Stitch, run **P1-A** then P1-B..E (section 6). Keep the project name "TARANG".
5. Start the role agents (P3-P8), one conversation each, all in this same workspace. Use `/status` in the Brain conversation to watch progress.

---

## 6. Prompt pack (copy-paste)

### P0 — Brain bootstrap (paste first, Dec 1)
```text
You are the TARANG Brain (orchestrator) for SNH'26 AI-04 SenseFusion. The build window is open.

1. Read AGENTS.md, then every file in .brain/: OBJECTIVE, SUMMARY, TODO, LAST_OUTPUT, PRD, ARCHITECTURE, CONTRACTS, DESIGN, DEPLOYMENT, ERROR_PLAYBOOK. View the three images in .brain/design/.
2. List all installed skills. Open the GRAVITAS skill's SKILL.md and read it completely. In .brain/SUMMARY.md > Skills write: what it does, when it triggers, and which roles should use it. If GRAVITAS is not installed, say so plainly and continue.
3. Verify tooling and print one line per tool: git, gh auth status, node >= 20, python 3.11, docker, and which Stitch MCP tools you can see.
4. Run scripts/setup.sh if not done. Commit the scaffold: scripts/commit.sh "chore: scaffold, CI/CD and guards" .gitignore scripts .githooks .github
5. Create the skeleton (you own this phase):
   - backend/: FastAPI app with GET /health returning {"status":"ok","version":..,"model_loaded":false}; requirements.txt (fastapi, uvicorn, pydantic>=2, sqlalchemy, numpy, scipy, pandas, pyarrow, librosa, soundfile, scikit-learn, xgboost, and CPU torch via --extra-index-url https://download.pytorch.org/whl/cpu); requirements-dev.txt (ruff, pytest, httpx); ruff + pytest config with a "slow" marker; one passing test.
   - backend/app/schemas/: Pydantic v2 models generated from .brain/CONTRACTS.md.
   - frontend/: Vite + React + TypeScript + Tailwind + vitest, with scripts lint, typecheck, test, build; one passing test.
   - docker-compose.yml (api + postgres), .env.example, README.md stub.
6. scripts/verify.sh -> scripts/commit.sh -> scripts/ci-watch.sh until CI is GREEN. If red, follow /heal. Do not move on while main is red.
7. Fan-out plan: for each role in AGENTS.md, break its Day-1 TODO items into tasks with exact file paths, inputs, outputs and an acceptance test. Write them into .brain/TODO.md. Do not implement role work yourself.
8. Update SUMMARY.md, TODO.md and the Latest block of LAST_OUTPUT.md.

Report: tool status, GRAVITAS summary, CI run id and status, the fan-out plan. Never create branches. Never commit .brain/, .agents/, AGENTS.md or .env*.
```

### P1 — Stitch prompts (run in Stitch; upload the three mockups as references)
**P1-A Design system + Command Center**
```text
Design a desktop-first (1440 px) industrial monitoring web app called TARANG (तरंग), tagline "When Sensors Fail, Intelligence Continues", part of the AstraX brand. Use the uploaded "variant-C minimal white" image as the layout reference; take the machine-context row (Spindle, Feed, Tool), the Observed/Inferred data-status card and the What-if quick-action panel from "variant-B"; take the teal/amber accents from "variant-A". Do not copy B's cream/brown theme or A's slanted cards.
Design system: midnight #0B2A33 sidebar, primary teal #0E7C7B, mint #D7F2EA, warning amber #F5921E, danger #D64545, background #F6F7F8, white cards with 1px #E6E9EC border, 12px radius. Fonts: Inter + JetBrains Mono for numbers. Modality colours: vibration teal, acoustic amber, current blue #1F6FEB, MTConnect grey dashed.
Screen: "Command Center". Header: machine selector (CNC MILL / VM20i), a "Replay" status badge (NOT "Live"), time-range selector, notifications, avatar. KPI row: Machine State chip, System Confidence (percent gauge), Active Modalities, Data Status (Observed / Inferred counts), Last Sensor Event. Context row: Spindle RPM, Feed mm/min, Tool condition. Main: Multi-Modal Signal View (4 stacked line series with failure windows shaded), Sensor Health list with reliability bars, status chips (OK / DEGRADED / FAILED / RECOVERING / UNAVAILABLE), Fusion Contribution donut with weights, Trust Envelope card (prediction, calibrated confidence, separate "ensemble uncertainty 0-1" with info tooltip, evidence chips Observed/Inferred, abstention state), Recent Events list with WARN/INFO tags, What-if panel with buttons Drop Vibration, Add Noise, Drift Signal, Multi-Failure and a primary Run button. Sidebar items: Command Center, Signals & Fusion, Failure Lab, Research Bench.
Include designs for the states: normal, one modality failed (amber, Ghost Channel inferred tag), abstained ("Insufficient evidence", striped neutral), recovering (teal outline with progress).
Use placeholder values only; every number will be replaced by API data.
```
**P1-B Signals & Fusion**
```text
Same design system. Screen "Signals & Fusion": top row of four Signal DNA cards (vibration, acoustic, current, MTConnect context) each with reliability score, failure type, noise/drift/freshness mini-indicators and a sparkline; a large Modality Negotiation Map (stacked area of fusion weights over time with failure markers); a Ghost Channel panel with side-by-side "Observed" vs "Inferred" embedding contribution, an "Inferred" amber diamond chip and an uncertainty band, plus a slot that later shows real-vs-inferred error after reconnect; per-modality waveform/spectrum tabs.
```
**P1-C Failure Lab**
```text
Same design system. Screen "Failure Lab": left, a fault builder form (modality, fault type: dropout / noise / drift / saturation / flatline / stale, severity slider, start and duration, seed) with Run and Clear; centre, a live timeline of the replay with injected fault bands and abstention markers; right, a Recovery Handshake stepper per modality: Failed -> Probation (N windows checked) -> Restoring (weight ramp 25/50/75/100%) -> Healthy, with pass/fail check rows (continuity, flatline, clipping, noise, drift); bottom, a comparison table "TARANG vs baselines under this fault" (Macro-F1, ECE, coverage).
```
**P1-D Research Bench**
```text
Same design system. Screen "Research Bench": experiment selector E1-E7; results table (method rows: B1 single-modality, B2 early fusion, B3 late fusion, B4 mask-aware, TARANG; columns Macro-F1, PR-AUC, ECE, Brier, coverage, selective risk, retention, each mean ± std); a risk-vs-coverage line chart; a calibration reliability diagram; an ablation bar chart; a footer note "Generated from stored experiment artifacts, config hash and seed shown".
```
**P1-E Trust Envelope drawer**
```text
Same design system. Right-hand drawer "Trust Envelope": predicted machine state, class probabilities, calibrated confidence, ensemble uncertainty with definitions, abstain decision and reason, evidence list with Observed (teal check) vs Inferred (amber diamond) per modality, fusion weights, model version, window id.
```

### P2 — Fan-out launcher (Brain; after P0 is green)
```text
Brain: Phase 0 is complete and CI is green. Launch the Day-1 fan-out.
For each role (data-eng, backend-eng, frontend-eng, devops-eng, qa-eng) confirm its Day-1 tasks in .brain/TODO.md have exact paths and acceptance tests. Then tell me the exact prompts I should paste into each role conversation (use the role prompts P3-P8 and fill in today's tasks). While they run, you: (a) watch `git log` and CI, (b) resolve cross-role questions by editing CONTRACTS.md and schemas ONLY via a single commit that also updates contract tests, (c) keep SUMMARY.md current every 2 hours of work. If two roles need the same file, you decide the owner and record it.
```

### P3 — data-eng
```text
You are data-eng. Read AGENTS.md and .brain/{OBJECTIVE,SUMMARY,TODO,LAST_OUTPUT,ARCHITECTURE,PRD}.md. Use the GRAVITAS skill if SUMMARY.md says it applies to your work.
Task 1 (GATE, first): inspect the MSM dataset under data/raw/. For config imi_vm20i verify: sound, accelerometer, current/power and MTConnect are all present for the same runs; timestamps align; labels exist (normal / abnormal / defective tool); sizes fit this machine. Write the verdict with counts per run and per class into .brain/SUMMARY.md. If it fails, propose the next config; do not fabricate or interpolate missing modalities.
Task 2: ingestion + validation CLI in backend/app/ingestion with typed errors; produce a run-level split manifest (group by run_id, stratified by class) saved to data/processed/splits.json.
Task 3: deterministic windowing (configurable length/hop) and per-modality features per ARCHITECTURE.md into Parquet; build a small demo replay subset and check the dataset licence before suggesting it be committed.
Tests: timestamp alignment; no run appears in two splits; feature determinism. Follow the work loop in AGENTS.md (verify -> commit.sh -> ci-watch -> update brain files).
```

### P4 — ml-eng
```text
You are ml-eng. Read AGENTS.md and .brain/ files. Dependencies: data-eng's feature Parquet and split manifest (wait for them; meanwhile write code against synthetic fixtures marked as such in tests only).
Build in this order, committing after each: (1) metric functions (Macro-F1, PR-AUC, ECE, Brier, coverage, selective risk, retention) in ml/metrics.py; (2) baselines B1-B4; (3) seeded fault injector (dropout, intermittent, noise, drift, saturation, flatline, stale); (4) Signal DNA health scorer trained on injected faults, report detection precision/recall; (5) reliability-conditioned fusion with modality-dropout training; (6) Ghost Channel regressors with real-vs-inferred error logging on reconnect; (7) 5-seed ensemble, temperature scaling, abstention thresholds tuned on validation runs; (8) recovery state machine per PRD FR-09; (9) experiment runner `python -m ml.run_experiments --all` for E1-E7 writing ExperimentResult JSON per CONTRACTS.md to artifacts/.
Rules: split by run, never touch test runs before the final evaluation, mean ± std over seeds, save config hash, never report an uncomputed number. If the proposed method does not beat baselines on a metric, record that truthfully in SUMMARY.md.
```

### P5 — backend-eng
```text
You are backend-eng. Implement exactly .brain/CONTRACTS.md. Order: DB models + repositories; ReplayService (iterate windows of a run, apply active FaultSpecs, call inference, emit StreamFrame with source "replay"); REST routes; /ws/stream WebSocket with polling fallback support; FaultService + recovery endpoints; experiments endpoints reading artifacts; events log. Keep route handlers thin; inference imports from backend/app/models. Bind to $PORT, read DATABASE_URL, CORS_ORIGINS. SQLite in tests, Postgres in compose. Until models exist, expose a clearly marked "dev" mode that never ships in prod. Add API tests; qa-eng owns contract tests. Follow the AGENTS.md work loop.
```

### P6 — frontend-eng
```text
You are frontend-eng. Read AGENTS.md, .brain/DESIGN.md and CONTRACTS.md. Using the Stitch MCP, fetch the TARANG project screens (list projects, then get each screen's HTML/CSS/assets and design tokens). If the MCP fails, use frontend/design-export/ instead.
Convert to React + TypeScript + Tailwind components in frontend/src: pages (CommandCenter, SignalsFusion, FailureLab, ResearchBench), components (KpiCard, SensorHealthList, FusionDonut, TrustEnvelopeCard, TrustEnvelopeDrawer, SignalChart (Plotly), EventsList, FaultBuilder, RecoveryStepper, ExperimentTable, SourceBadge), an api/ client typed from CONTRACTS, a useStream hook (WebSocket, auto-reconnect, polling fallback).
Hard rules: no hard-coded metrics; every widget has loading/empty/error/healthy/degraded/failed/recovering/abstained states; header badge reads "Replay"; confidence and uncertainty are separate, labelled quantities; Inferred values show the amber chip + uncertainty. Add vitest tests for TrustEnvelopeCard and SensorHealthList. Follow the AGENTS.md work loop.
```

### P7 — qa-eng
```text
You are qa-eng. You do not write features. Build and maintain: (1) contract tests that hit every endpoint and validate against the Pydantic schemas in CONTRACTS.md; (2) leakage tests that load the split manifest and fail if any run_id appears in more than one split, and that fail if features were computed using test-run statistics; (3) metric tests against hand-computed fixtures (ECE, Brier, selective risk, retention); (4) fault-injector determinism tests (same seed, same output); (5) an end-to-end script tests/e2e/demo_flow that performs the three-stage demo: normal -> inject vibration dropout (weights shift, uncertainty rises, abstain when warranted) -> reconnect (handshake phases, Ghost Channel error reported).
Adversarial review: after each ml-eng commit, look for leakage, overfitting, unseeded randomness and suspiciously good metrics; file defects in .brain/TODO.md under Defects with reproduction steps. Do not weaken any test.
```

### P8 — devops-eng
```text
You are devops-eng. Keep .github/workflows green and fast. Tasks: backend/Dockerfile and frontend build per .brain/DEPLOYMENT.md; docker-compose.yml with healthchecks; make `docker compose up --build` work from a clean clone; verify ci.yml passes on the real repo; configure cd.yml against the secrets/variables listed in DEPLOYMENT.md; after the first deploy run scripts/smoke.sh and record URLs in SUMMARY.md. Add caching where it cuts CI time. Never print secrets. If cd.yml fails, run /heal.
```

### P9 — doctor (self-heal; run on any red)
```text
/heal
You are doctor. Read .brain/ERROR_PLAYBOOK.md, DEPLOYMENT.md, ARCHITECTURE.md, CONTRACTS.md, LAST_OUTPUT.md and the newest file in .brain/ci/. Find the root cause of the failing command, fix the minimum set of files, add a regression test, run scripts/verify.sh, commit with scripts/commit.sh, watch CI/CD, and add a "Learned fixes" line to the playbook. Maximum 3 attempts per error signature, then record a [!] blocker. Never skip tests, loosen thresholds or touch unrelated files.
```

### P10 — daily kickoff and close (Brain)
```text
/boot
Then: report yesterday's results, today's gate, and the top-5 TODO items per role. Flag stale [~] items. Re-plan if a gate failed.
```
```text
/endsession
Ensure everything finished is pushed to main and CI is green, SUMMARY/TODO/LAST_OUTPUT are current, and `git ls-files` contains none of .brain/ .agents/ AGENTS.md .env.
```

### P11 — Demo rehearsal + README (Brain, Day 6)
```text
Write README.md for the public repo: problem, why it matters, architecture diagram (mermaid), what is observed vs inferred, how to run (one command), dataset citation and licence, experiment results copied from artifacts (never typed by hand), honest limitations (single machine config, replay not live CNC, small dataset), and a 3-minute demo script: normal -> disconnect vibration -> show weights/uncertainty/abstention -> reconnect -> Ghost Channel error reveal -> Research Bench. Add a disclosure section: what was built during the SNH window and what tools (Antigravity, Stitch) were used. Then run the demo end to end on the deployed URLs and list anything that fails.
```

---

## 7. Daily runbook and gates

| Day | Gate (do not pass unless true) |
|---|---|
| **Dec 1** | Dataset feasibility verdict written. CI green on main. Contracts frozen. Command Center designed in Stitch. |
| **Dec 2** | Features Parquet exist. Baselines B1-B3 produce real numbers on held-out runs. Fault injector deterministic. 4 screens designed. |
| **Dec 3** | Reliability fusion beats or honestly fails to beat B3/B4. Backend streams real inference over WebSocket. Command Center shows real data. |
| **Dec 4** | Calibration + abstention work. E1-E7 run end to end. Failure Lab injects and reconnects on the live replay. |
| **Dec 5** | Backend + frontend deployed, smoke green. e2e demo script passes. Research Bench shows stored artifacts. |
| **Dec 6** | Clean-clone reproduction works. README with honest results. Submission done before the official deadline (check it). |

**Cut list if you fall behind (in this order):** What-if comparisons → Failure Fingerprint taxonomy view → Modality Negotiation polish → Ghost Channel UI (keep the backend metric) → E7. **Never cut:** baselines, calibration/abstention, recovery handshake, observed-vs-inferred labelling, CI.

---

## 8. CI/CD behaviour

- **ci.yml** (every push to main): `guard` (forbidden files + gitleaks) · `backend` (ruff + pytest; skipped cleanly until `backend/requirements.txt` exists) · `frontend` (lint, typecheck, vitest, build) · `docker` (build if Dockerfiles exist).
- **cd.yml** (after ci succeeds on main): Railway deploy → Vercel deploy → `scripts/smoke.sh`. Deploy steps skip with a notice if a token is missing.
- **gitleaks note:** the action is free for personal repos; organisation repos need a licence key.
- **Railway/Vercel flags** (`railway up --service ... --ci`, `vercel pull/build/deploy --prebuilt`) follow their current CLIs. If a CLI changes, `/heal` will see the log; check their docs.
- **Because you push straight to main**, CI cannot block a bad commit. The protection is local: `scripts/verify.sh` (same checks as CI) runs in `.githooks/pre-push`, and `/ship` always follows with `scripts/ci-watch.sh`.

## 9. How self-healing works

`ci-watch.sh` / `smoke.sh` fail → logs saved to `.brain/ci/` and appended to `LAST_OUTPUT.md` → `/heal` (doctor) reads ERROR_PLAYBOOK + DEPLOYMENT + ARCHITECTURE + CONTRACTS + the log → reproduces → fixes root cause → adds regression test → verify → commit → watch → records "Learned fixes". After 3 failed attempts on one signature it marks a blocker and the Brain re-plans. The playbook grows during the build, so repeat errors resolve faster.

## 10. Design review of your three mockups

- Use **Variant C** as the base, B's context/data-status/what-if panels, A's accents (see `.brain/DESIGN.md`).
- Fix before building: "Live Monitoring" → **Replay**; 94.2 % confidence + 6.8 % uncertainty sum to 101 % → define them as two different quantities (calibrated confidence vs ensemble entropy); duplicated "-0.5" axis tick; MTConnect shown as a sensor at 0 % → show as **context** with an explanation; mock numbers are placeholders.
- Four routes cover the eight sidebar items: Signal Observatory + Fusion Intelligence + Ghost Channel → *Signals & Fusion*; Failure Lab + Recovery Center + What-if Lab → *Failure Lab*; Trust Envelope → drawer.

## 11. Final submission checklist

- [ ] `git ls-files | grep -E '^(\.brain|\.agents|AGENTS\.md|GEMINI\.md|\.env)'` prints nothing
- [ ] CI green on the last commit; CD green; deployed URLs pass `scripts/smoke.sh`
- [ ] Every number in README/UI traces to an artifact produced by code in the repo
- [ ] Dataset citation + licence; AI-tool disclosure; no pre-Dec-1 commits
- [ ] 3-minute demo rehearsed on the deployed build, with a screen-recorded backup
- [ ] Only `main` exists on the remote
