# TARANG — Judge & Technical Cross-Examination Q&A (32 Tough Questions)

Everything below reflects verified codebase behavior and **DEV-only (`n = 799` windows across 9 DEV runs)** results. Sealed outer-test runs (`dataset4`, `dataset5`) remain untouched.

---

### A. Scientific Honesty, Metrics & Failures

1. **Q: Why didn't TARANG achieve high Macro-F1 (e.g. `0.3511` on `E1` clean vs `0.3771` for `B4_mask_aware`) or claim superior calibration?**
   - **A:** Across the 9 small DEV CNC runs (`n=799` windows across `normal`, `abnormal`, `defective_tool`), cross-run domain shift makes generalization weak (`E1` Macro-F1 `0.3511` vs `UniformRandomNull` `0.3316`, `StratifiedRandomNull` `0.3328`, `MajorityNull` `0.1824`). Nested temperature search hit its upper bound (`~10.0`: `[7.4409, 7.8685, 5.0044, 9.999995, 9.999994]`, `T_deploy = 9.999995`), producing `E1` 5-seed ECE `0.0777` / Brier `0.6744` (`0.0594` / `0.6733` single-seed OOF) compared against `UniformRandomNull` (`0.0517` ECE / `0.6667` Brier) and `StratifiedRandomNull` (`0.0000` ECE / `0.6620` Brier). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health.

2. **Q: Under `E2` (Vibration Drop), TARANG's Macro-F1 jumps to `0.5212`! Does dropping vibration actually make TARANG *better*?**
   - **A:** **No — and our Claims Policy forbids claiming that.** In DEV folds, cross-run variance on the vibration channel hurts transfer across runs, so masking vibration removes a noisy channel on those DEV splits (`E2` ECE `0.2190` / Brier `0.6529` vs `UniformRandomNull` `0.0517` / `0.6667` and `StratifiedRandomNull` `0.0000` / `0.6620`). That is cross-run domain shift, not real resilience from losing a sensor.

3. **Q: Why is `ACOUSTIC NOISE` (`E3`) your headline demo fault instead of `Vibration Drop`?**
   - **A:** Because `E3` (`noise_acoustic`, severity `0.6` DEV) avoids domain-shift artifacts and demonstrates Signal DNA + reliability-conditioned fusion weighting: single-modality `B1_acoustic` drops (`0.3757 -> 0.1698`), while TARANG zeros the noisy acoustic channel weight and shifts fusion weight to vibration & power (`0.2569` Macro-F1, ECE `0.1430` / Brier `0.6964` vs `UniformRandomNull` `0.0517` / `0.6667` and `StratifiedRandomNull` `0.0000` / `0.6620`; we do **not** claim better calibration or higher accuracy than baselines).

4. **Q: Why did you reject your confidence gate (`AUROC 0.5075`) and Mahalanobis OOD gate (`AUROC 0.5943`)?**
   - **A:** Both 1,000-rep run-cluster 95% CIs (`[0.3600, 0.7130]` and `[0.4844, 0.7448]`) include `0.50`, meaning neither metric reliably separates correct from incorrect DEV predictions above chance (`E1–E4` pooled ECE `0.0898` / Brier `0.6736` vs `UniformRandomNull` `0.0517` / `0.6667` and `StratifiedRandomNull` `0.0000` / `0.6620`). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health (`sensor_health_min = 0.55`, requiring `>= 2` healthy physical modalities).

5. **Q: What happened with `Ghost Channel` (`DEFECT-03`) and `Spindle-Order Normalization`?**
   - **A:** Both are documented **negative results**: Ghost Channel reconstruction trailed the healthy mean-embedding baseline across all three physical modalities (`ml/results/ghost_channel_dev.json`), and spindle-order features yielded `E1` BalAcc `0.3786` (CI `[0.2702, 0.6019]` overlapping uniform random null `[0.3010, 0.3660]`). Both were kept disabled (`ghost: null`) rather than shipped as theater.

6. **Q: Wait — why does your live API right now show `"tarang-dataset-availability-only"` with `abstained: true` even on normal frames?**
   - **A:** Because outer-test runs `dataset4` and `dataset5` remain **sealed**, and final weight promotion (`python -m ml.promote --version v0.1.0`) happens strictly after human `FREEZE APPROVED <canonical_sha256>` signoff (`DEFECT-04` freeze candidate already passed Torch-vs-NumPy `--dry-run` parity `<= 5.17e-08`). Until promoted, `InferenceService` fails closed cleanly: `SignalDNA`, dynamic modality weighting, and recovery handshake run live, while classification outputs uniform priors cleanly.

7. **Q: How was `DEFECT-11` (nested fold vs pooled temperature in `E1..E5.json`) resolved, and why did `T` approach `10`?**
   - **A:** Resolved cleanly in `ml/run_experiments.py` without touching the freeze files: `E1..E5` DEV runs now score each fold strictly with `nested_fold_temperatures[k]` (`[7.4409, 7.8685, 5.0044, 9.999995, 9.999994]`, upper bound `~10.0`), yielding honest 5-seed ECE/Brier (`E1`: `0.0777` / `0.6744`, `E4`: `0.0882` / `0.6739`, `E5`: `0.0888` / `0.6832`) compared alongside `UniformRandomNull` (`0.0517` / `0.6667`) and `StratifiedRandomNull` (`0.0000` / `0.6620`). `trust_calibration_dev.json` reports the single-seed OOF `E1` ECE (`0.0594`) and Brier (`0.6733`). Because cross-run signal is weak, softmax temperature maximization drove `T` to the `10.0` ceiling so posteriors stay near uniform.

8. **Q: How did you verify `fault_bank.parquet` doesn't leak `dataset4` or `dataset5` or inflate scores?**
   - **A:** `fault_bank.parquet` (`0.756 MB`, `2,896` rows) covers strictly demo DEV runs (`dataset16`, `dataset17`, `dataset3`) across `8` presets at severities `0.5` & `1.0`, generated via the raw signal-level injector, and every preset is verified monotone decreasing in Signal DNA reliability (`noise_acoustic`: `0.9976 -> 0.4613 -> 0.1379`).

---

### B. ML Pipeline, Leakage & Split Hygiene

9. **Q: How do you guarantee zero temporal autocorrelation leakage between train, val, and test?**
   - **A:** Every split in `backend/app/ingestion/splitter.py` partitions strictly by **machining run (`run_id`)**, enforced by assertion guards (`train & val == {}`, `(train | val) & test == {}`) and verified automatically by `backend/tests/leakage/`.

10. **Q: Where were `FoldResidualizedPreprocessor`, `MahalanobisOODDetector`, `SignalDNA`, and temperature scaling fit?**
    - **A:** Inside each CV fold strictly on training/DEV splits (`tests/e2e/` / `tests/chaos/` & `backend/tests/leakage/` verify fold isolation and check that `dataset4/5` never touch calibration or fault bank).

11. **Q: How did you fix `DEFECT-04` (trial selection)?**
    - **A:** Replaced retention-ratio selection (which rewarded weak `E1` denominators on `trial 12`) with highest mean absolute `Balanced Accuracy` across `E1–E4` (tie-broken by `E1`), selecting `trial 13` (`681844e57e2bbae0`).

12. **Q: Why does PyTorch not appear in `backend/requirements-runtime.txt`?**
    - **A:** Render Free containers have `512 MB` RAM and modest CPU. `ml/promote.py` exports fusion MLPs + preprocessor weights into pure NumPy (`403 KB`, verified `<= 5.17e-08` max abs diff against PyTorch) while `SignalDNA` runs single-threaded (`n_jobs=1`, `threadpool_limits(1)`).

13. **Q: Wait — why did `SignalDNA` have false alarms on `61 / 2,397` clean windows (`model_manifest.json`)?**
    - **A:** On clean DEV runs, raw channels occasionally exhibit natural sampling jitter/spikes (`natural_gap_flag` on irregular runs like `dataset16`), producing mild low reliability on rare edge windows; combined with our `>= 2` healthy modalities rule and `N = 5` probation window count, transient single-window drops don't falsely lock out fusion.

---

### C. Recovery State Machine & Fault Mechanics

14. **Q: Why not restore a reconnected sensor immediately at weight `1.0`?**
    - **A:** Abrupt reconnection risks feeding unstabilized noise/drift spikes directly into fusion predictions. Our `RecoveryStateMachine` requires **`5` consecutive clean probation windows** (`reliability >= 0.55`, `failure_type == "none"`, `|drift_mean_z| <= 2.5`, `|drift_slope_z| <= 2.5`), then ramps weight smoothly (`0.25 -> 0.50 -> 0.75 -> 1.00`). In `E6`, ramping cut prediction flip rate (`0.3565 < 0.3828`) and max weight jump (`0.2289 < 0.3206`).

15. **Q: What happens if a sensor reconnects while still drifted (e.g., calibration offset after maintenance)?**
    - **A:** Any violation of `|drift_mean_z| <= 2.5` or `|drift_slope_z| <= 2.5` or `reliability < 0.55` triggers immediate rollback to `FAILED` (`weight_multiplier = 0.0`). In `E7` (`9` trials across `dataset16/17/3` at severities `0.25, 0.5, 1.0`), `false_restore_rate` was **`0.0000`** (`0/9`).

16. **Q: Why did `E6` report `restore_success_rate = 0.6667` instead of `1.0`?**
    - **A:** Because `dataset17` only contains `15` windows total — shorter than inject + `5` probation + `4` restoring windows (`8`-window ramp latency once clean), while `dataset16` (`305.79 ms`) and `dataset3` (`208.39 ms`) both completed full restoration cleanly.

17. **Q: Why does Failure Lab forbid fault injection on `MTConnect`?**
    - **A:** `MTConnect` carries machine context metadata (RPM, feed rate, tool ID) with `weight = 0.0` in physical fusion; injecting physical sensor failures on it returns `422`.

18. **Q: What happened when switching from a faulted run (`dataset16`) onto a clean run (`dataset3`) during audit?**
    - **A:** We caught **`DEFECT-13`**! Previously `ReplayService.start` did not reset `RecoveryService` trackers across runs and `DELETE /api/failures` omitted `run_id`, leaving `acoustic` permanently `FAILED` (`weight = 0.0`) on clean runs. Fixed and regression-tested in `tests/chaos/test_final_audit_regressions.py`.

---

### D. Replay Timing, Sync & Frontend UX

19. **Q: Is the UI replay driven by hardcoded `500 ms` `setInterval` timers or real dataset timestamps?**
    - **A:** Real dataset timestamps! `ReplayService` steps based on each window's true `next_hop_s / speed`. Empirically on `dataset16` (`2x`), measured WS frame intervals matched `3.5s -> 1751.2ms`, `4.5s -> 2268.5ms`, `0.5s -> 223.4ms`, `4.0s -> 2002.9ms`; on `dataset3`, `1x/2x/4x` hit `512.1ms / 256.3ms / 135.7ms` median intervals.

20. **Q: Why did `dataset16` show a `Gap +3.0s` chip?**
    - **A:** `dataset16` has natural inter-window gaps (`0.5s–4.5s`). Surfacing the source gap explains real wait intervals honestly rather than hiding irregular data behind fake smooth streaming.

21. **Q: Why does UI `Elapsed` sometimes differ from `Source: t=...s`?**
    - **A:** `Source` shows original CNC recording offset (`8.6s–286.5s`); `Elapsed` shows continuous wall-clock playback duration (freezing on `Pause`, resetting on `Restart`). Both scale cleanly without Drift.

22. **Q: What happens if two hackathon judges open the hosted Vercel URL simultaneously from the same laptop/Wi-Fi?**
    - **A:** Two fixes protect them cleanly: `SessionReplayManager` (`DEFECT-09`) isolates per-tab state by session ID + `RLock`, and HTTP mutation rate limiting (`DEFECT-08`) keys on `(session_id + IP)` at `120/min` instead of a tiny IP-only quota.

23. **Q: How does the app survive Render Free cold starts or total backend downtime during a live demo?**
    - **A:** After `1.8 s`, UI shows a non-alarming `"Backend waking up"` state while retrying; if `/health` doesn't respond within `10 s`, it switches cleanly to validated `frontend/public/demo-recording.json` (`110 KB`, `26` real `dataset3` frames, explicitly badged `Recorded demo session (offline)` — and rejects corrupt bundles via `DEFECT-15` fix).

---

### E. Security, Production Readiness & Governance

24. **Q: Why did `/health?utm_source=chatgpt.com` previously fail, and did fixing it weaken validation?**
    - **A:** `no_extra_query` originally rejected ALL query parameters globally with `422`. We explicitly allowlisted only standard analytics tracking keys (`utm_*`) while preserving `422` rejection on arbitrary params (`?bogus=1` verified `422`).

25. **Q: Could an attacker hijack `/ws/stream` cross-origin (CSWSH) or spoof `X-Forwarded-For` to bypass rate limits?**
    - **A:** Prior to our final audit, yes (`DEFECT-14`). We patched `/ws/stream` to validate handshake `Origin` against `settings.cors_origins_list` in `TARANG_ENV=prod` (`1008` reject) and updated `get_client_ip()` to use rightmost proxy hop `hops[-1]` instead of client-spoofable leftmost `hops[0]`.

26. **Q: How do you prevent XSS in telemetry event logs, run labels, or `abstain_reason`?**
    - **A:** Pure React JSX escaping (no `dangerouslySetInnerHTML`), CSV formula neutralization, CSP/HSTS/nosniff headers, and automated adversarial payload verification (`XssSecurity.test.tsx`).

27. **Q: Why were `Render` and `Vercel` deployment steps skipped in GitHub Actions CD?**
    - **A:** Code, `backend/Dockerfile`, `frontend/vercel.json`, and `scripts/smoke.sh` are complete and CI-verified (`docker build` + port `10000` health smoke passed), **however** cloud secrets/vars (`VERCEL_TOKEN`, `BACKEND_URL`, `FRONTEND_URL`) belong to the repository owner and remain unconfigured — reported transparently as **`BLOCKED`** until set.

28. **Q: Why don't `scripts/verify.sh` and CI run `tests/security` or `tests/e2e`?**
    - **A:** Logged openly as `DEFECT-12` (Low): default CI runs fast `backend/tests` + `frontend` + `docker build`; all `55` root `security/chaos/contract/leakage` tests + Playwright `e2e` + `DoD` ran and passed cleanly during this release audit.

29. **Q: Did any dependency security scans fail?**
    - **A:** Zero findings across all three checks on Dec 4: `pip-audit -r backend/requirements-runtime.txt` (`0` vulnerabilities), `bandit -r backend/app -ll` (`0` Medium/High across `8,009` LOC), and `npm audit` (`0` vulnerabilities across `298` packages).

30. **Q: Does TARANG store user accounts, secrets, or sensitive raw telemetry on disk in production?**
    - **A:** No. Ephemeral state lives in `/tmp/tarang.db` per container lifecycle; packaged demo inputs contain only precomputed DEV demo subsets; `.brain/`, `.env*`, and `artifacts/` are gitignored and checked by CI `guard`.

31. **Q: What Accessibility and Core Web Vitals targets did the frontend meet?**
    - **A:** Lighthouse Desktop (`artifacts/final_audit/e2e/lighthouse_after.json`): **Performance `99`**, **Accessibility `100`**, **Best Practices `96`**, `FCP 0.6s`, `LCP 0.9s`, `CLS 0.001`, `TBT 0ms`. Live `axe-core` audit across all 4 routes: `0` serious/critical violations (`0` total) and `0 px` horizontal overflow at `1440×900`, `1024×768`, `768×900`, `390×844`, and `200%` zoom.

32. **Q: What single command reproduces your DEV result tables directly from JSON artifacts?**
    - **A:** `python scripts/results_to_md.py` reads directly from `backend/model_store/experiments/E1..E7.json` and `ml/results/` without hardcoding or network calls.
