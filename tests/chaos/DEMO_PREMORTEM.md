# Live Demo Pre-Mortem — 20 Failure Modes (D4-QA Addendum — Item I)

Every failure mode mapped to verification evidence and concrete mitigation/status:

1. **Empty or missing dataset files in container** → `test_premortem_missing_data_corrupt_model_and_empty_store_fail_closed` verifies fail-closed HTTP `503` on `/api/runs` (no silent fake dev data in `prod`) and clear UI retry state.
2. **Corrupt or missing `signal_dna.joblib`** → Verified clean fallback to `AvailabilityOnlyHealthProvider` (`/health` returns `model_loaded: false`); UI labels `"STANDBY"` / `"Insufficient evidence: no calibrated model yet"`.
3. **Sleeping Hugging Face Space / slow backend cold start (> 2 s)** → Frontend shows `"Backend waking up"` banner after `1.8s` (`useStream.ts` / `Layout.tsx`) instead of hanging on a blank spinner; `keepalive.yml` pings `/health` every 12h.
4. **Slow initial frontend load on laptop (> 3 s TTI)** → `plotly.js-dist-min` (`1.43 MB` gzipped) lazy-loaded dynamically; main entry JS is `117.83 kB` gzipped.
5. **WebSocket blocked by restrictive venue/corporate proxy** → `useStream.ts` automatically falls back cleanly to 2-second REST polling (`/api/trust/latest`, `/api/sensors/health`, `/api/events`, `/api/recovery/status`).
6. **Wrong `VITE_API_BASE_URL` or `CORS_ORIGINS` mismatch** → `test_hostile_cors_headers_and_prod_docs_disabled` confirms strict CORS; documented required Space variable `CORS_ORIGINS` & Vercel `VITE_API_BASE_URL` (`cd.yml` validates deployment health).
7. **Default `localhost:8000` fallback left in production bundle if `VITE_API_BASE_URL` omitted** → Static bundle check in `test_frontend_attacks.py` tracks build-time tokens; `cd.yml` passes `VITE_API_BASE_URL` cleanly on Vercel build.
8. **Host browser goes offline mid-demo** → `useStream.ts` listens to `online`/`offline` events and displays explicit `"Offline — browser network connection unavailable"` alert banner.
9. **WebSocket drops mid-stream (reconnect storm)** → Exponential backoff (`2s -> 15s`) + `wsReconnectAttempt` UI notice; `test_ws_rapid_churn_many_sessions_and_reconnect_storm_memory_bounded` proves bounded RSS.
10. **Uncaught runtime JS/console errors from unexpected JSON/malformed WS** → `useStream.ts` `ws.onmessage` guards schema shape (`!frame || !frame.trust || !Array.isArray(frame.modalities)`) inside `try/catch`; Plotly wrapped in `PlotlyErrorBoundary` with SVG fallback.
11. **Small viewport / judge phone (`390px`) or `200%` projector zoom** → Collapsible sidebar drawer (`lg:hidden`), wrapping grids, and `< 640px` explicit read-only mobile mode prevent overflow or accidental mis-taps.
12. **Stale browser cache after last-minute deploy** → Vite hashes every asset filename (`index-[hash].js`, `index-[hash].css`) for automatic cache busting on Vercel.
13. **Venue Wi-Fi NAT triggers `30/min` per-IP rate limit across multiple judges** → *Flagged in TODO.md > Defects*: all attendees behind one venue NAT IP share one `30/min` mutation quota; rate-limit should prefer `(ip, session_id)` keying for demo traffic.
14. **All 3 physical sensors fail simultaneously (division-by-zero / NaN crash)** → `test_premortem_every_modality_fails_cleanly_abstains_without_divide_by_zero` proves clean `weight=0.0`, `observed_count=0`, `abstained=True`.
15. **Abstention screen looks "broken" to judges** → `AbstainReasonCard` explains `"Insufficient evidence, here is why"` with icons, sensor causes, and real `/api/experiments` risk-coverage context.
16. **Confusion between replay dataset vs live CNC telemetry** → Persistent `REPLAY` badge, `"Replay telemetry"` copy, and honest `"Recorded label (hidden from the model)"` chip prevent false claims.
17. **Conference room low projector contrast** → `axe-core` audit (`0` serious/critical violations), hatched abstention patterns, high-contrast chips (`#991B1B`/`#0A5C5B`), and Chart Data Table toggle.
18. **Hostile attendee sends binary WS frames or oversized payloads (`>16 KB` HTTP / `>1 KB` WS)** → Caught live binary WS `KeyError: 'text'` defect in `stream.py:59` (`DEFECT-05`); `16 KB` HTTP (`413`) and `1 KB` WS (`1009`) verified.
19. **Database grows unbounded or locks under SQLite contention** → Per-session row pruning (`250` rows / `32` faults) + sanitized `500` error envelope verified in `test_state_and_race.py`.
20. **Accidentally leaking held-out test runs (`dataset4`, `dataset5`)** → `DatasetFrameSource` filters strictly to `('train', 'val')`; verified absent from `/api/runs` in `test_demo_premortem.py` and `test_dataset_replay.py`.
