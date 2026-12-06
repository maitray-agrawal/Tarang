# TARANG — Verified Numbers for Submission (`SNH'26 | AI-04 SenseFusion`)

**Repo:** https://github.com/maitray-agrawal/Tarang · **Live:** https://astra-tarang.vercel.app · **Video:** https://youtu.be/juQ7nXV7CEk · **Deployed SHA:** [`/version`](https://tarang-api-555m.onrender.com/version)

> **Scope & Honesty Guardrail:** Every quantitative claim below comes exclusively from stored **DEV** evaluation artifacts (`9` non-empty runs, `n = 799` windows of Kaggle `imi_vm20i`, CC BY 4.0) and measured runtime benchmarks. **Outer test runs (`dataset4`, `dataset5`, `n = 169` windows) remain sealed and untouched.** The live Render backend runs `tarang-dataset-availability-only` (`SignalDNAHealthProvider` + Ghost Channel v2 `history_hold_conformal` + sensor-health abstention + recovery handshake; fusion classification head is **DEV-only and not promoted**).

---

## 1. Master Submission Numbers Table

| Metric | Verified Value | Plain-English Meaning | Source JSON Path & Field |
|---|---|---|---|
| **DEV Corpus Scope** | `9` runs, `799` windows (`train+val`); `2` test runs (`169` windows) sealed | Leakage-free run-level cross-validation; zero window-level splitting | `ml/results/trust_calibration_dev.json -> metrics_summary.E1_clean.n_samples` (`799`), `excluded_test_runs` (`["dataset4","dataset5"]`) |
| **Frozen Config Hash & Seeds** | `681844e57e2bbae0`, `trial 13`, `5` seeds `[42..46]` | Trial selected by highest DEV mean `E1–E4` Balanced Accuracy (`0.4292`) | `ml/results/search_summary.json -> winning_config_hash`, `ml/results/trust_calibration_dev.json -> winning_trial_id, seeds` |
| **E1 Clean Macro-F1 (5 seeds)** | `0.3511 ± 0.0406` (vs `0.3316` UniformNull, `0.3328` StratifiedNull, `0.3771` B4) | Clean multiclass accuracy sits near random chance across runs | `ml/results/experiments/E1.json -> rows[method=="TARANG"].macro_f1` |
| **E1 OOF Macro-F1 & Run-Cluster 95% CI** | `0.3398` pooled (`seed=42`); bootstrap mean `0.3387`, **95% CI `[0.1977, 0.4669]`** (`967` valid draws) | Wide run-cluster CI spans random chance due to single-class run shift | `ml/results/tarang_e1_e4_dev.json -> scenarios.E1.TARANG.pooled_oof_macro_f1`, `run_cluster_bootstrap.macro_f1` |
| **E1 Calibration (5-seed Nested ECE / Brier)** | **ECE `0.0777 ± 0.0504`**, **Brier `0.6744 ± 0.0086`** vs **UniformNull `0.0517` / `0.6667`** & **StratifiedNull `0.0000` / `0.6620`** | Near-uniform output; nested temperatures hit `~10.0` ceiling (`T_deploy = 9.999995`) | `ml/results/experiments/E1.json -> rows[TARANG, UniformRandomNull, StratifiedRandomNull]` |
| **Single-Seed OOF Calibration (E1 & E1–E4)** | E1 OOF ECE `0.0594` / Brier `0.6733`; E1–E4 pooled ECE `0.0898` / Brier `0.6736` vs UniformNull `0.0517` / `0.6667` & StratifiedNull `0.0000` / `0.6620` | Fold-nested temperature `[7.4409, 7.8685, 5.0044, 10.0000, 10.0000]` cannot beat uniform null | `ml/results/trust_calibration_dev.json -> nested_fold_temperatures, metrics_summary` |
| **Error-Prediction AUROC (Negative Result)** | Confidence AUROC `0.5075` (`[0.3600, 0.7130]`); Mahalanobis OOD `0.5943` (`[0.4844, 0.7448]`) | Both 95% CIs include `0.50`; **neither adopted** — sensor health drives abstention | `ml/results/trust_calibration_dev.json -> metrics_summary.E1_E4_pooled.confidence_error_auroc, mahalanobis_ood_error_auroc` |
| **E2 Vibration Dropout (Shift Caveat)** | Macro-F1 `0.5212 ± 0.0347`, **ECE `0.2190 ± 0.0441` / Brier `0.6529`** vs UniformNull `0.0517` / `0.6667` & StratifiedNull `0.0000` / `0.6620` | Reflects **cross-run vibration domain shift**, NOT resilience (do not brag on `1.4944` retention) | `ml/results/experiments/E2.json -> rows[TARANG, UniformRandomNull, StratifiedRandomNull]` |
| **E3 Acoustic Noise `0.6`** | TARANG `0.2569` F1 (`B1_acoustic 0.1698`, `B4 0.2320`); **ECE `0.1430 ± 0.0239` / Brier `0.6964`** vs UniformNull `0.0517` / `0.6667` & StratifiedNull `0.0000` / `0.6620`; coverage `0.7297` | Signal DNA isolates acoustic fault; fusion zeroes acoustic weight | `ml/results/experiments/E3.json -> rows[TARANG, B1_acoustic, B4_mask_aware, UniformRandomNull, StratifiedRandomNull]` |
| **E4 Power Dropout** | Macro-F1 `0.3519 ± 0.0417`, **ECE `0.0882 ± 0.0567` / Brier `0.6739`** vs UniformNull `0.0517` / `0.6667` & StratifiedNull `0.0000` / `0.6620`; coverage `0.9725` | Minimal impact when power is dropped (`97.25%` coverage) | `ml/results/experiments/E4.json -> rows[TARANG, UniformRandomNull, StratifiedRandomNull]` |
| **E5 Dual Fault (Vib + Aco Noise)** | **Coverage `0.0000`** (`100%` abstention), **ECE `0.0888 ± 0.0339` / Brier `0.6832`** vs UniformNull `0.0517` / `0.6667` & StratifiedNull `0.0000` / `0.6620` | Rule `(a)` (`>= 2` healthy sensors) withholds all predictions under dual fault | `ml/results/experiments/E5.json -> rows[TARANG, UniformRandomNull, StratifiedRandomNull]` |
| **Signal DNA (Raw, Clean FPR / Fault Recall)** | Overall FPR `3.15%` (`[2.03%, 4.87%]`), Recall `97.48%` (`[97.25%, 97.69%]`); Vib FPR `3.48%` / Rec `99.93%`; Aco FPR `2.49%` / Rec `99.74%`; Pwr FPR `3.48%` / Rec `91.97%` | Offline raw-domain health accuracy on DEV windows (synthetic sweep `97%` faulty) | `ml/results/signal_dna_repaired.json -> raw.clean_window_false_alarm, raw.reliability_calibration_summary` |
| **Signal DNA (Live 32-pt, Clean FPR / Recall)** | Overall FPR `2.54%` (`[1.99%, 3.26%]`), Recall `90.25%` (`[90.04%, 90.45%]`); Vib FPR `3.63%` / Rec `75.43%`; Aco FPR `1.38%` / Rec `100.00%`; Pwr FPR `2.63%` / Rec `96.15%` | Live runtime 32-pt `SignalDNAModel` false alarm & injected fault detection | `ml/results/signal_dna_repaired.json -> replay_32pt.clean_window_false_alarm, replay_32pt.reliability_calibration_summary` |
| **Fault Bank Monotonicity** | `8 / 8` presets monotonically drop reliability (`noise_acoustic`: `0.9976 -> 0.4613 -> 0.1379`), `2,896` rows (`793,090` B) | Precomputed fault scenarios from `ml/fault_injector.py` over DEV demo runs | `ml/results/fault_bank_report.json -> all_presets_monotone_fall, presets` |
| **E6 Recovery Latency & Stability** | **`8.0` windows** completed mean (`median 8.0`, `[8, 8]` on `dataset16`/`dataset3`; `dataset17` `15`-win truncated); **`257.09 ms`** mean (`[208.39, 305.79]` ms); restore rate `0.6667`; flip rate `0.3565 < 0.3828` abrupt; max weight jump `0.2289 < 0.3206` abrupt | Gated `FAILED -> PROBATION(N=5) -> RESTORING(0.25..1.0) -> HEALTHY` ramp lowers prediction flips & weight jumps | `ml/results/recovery_e6_e7_dev.json -> E6_recovery_latency_and_stability` |
| **E7 Drifted Probe False Restores** | **`0 / 9` (`0.0000`)** false restores across `3` demo runs × `3` severities | Probation + drift `z`-gate blocks drifted sensors from falsely re-entering fusion | `ml/results/recovery_e6_e7_dev.json -> E7_drifted_sensor_false_restore` |
| **Live Render `/health` Latency** | **`p50 = 155.28 ms`**, **`p95 = 257.58 ms`** (`20` warm calls; `min 101.17`, `max 360.79` ms) | Warm response latency of deployed Render Free instance | Measured live against Render `/health` (`2026-12-06`) |
| **WebSocket `1x` Frame Timing (`dataset3`)** | **`p50 = 512.09 ms`**, **`p95 = 524.35 ms`** (`1.95 fps` vs `2.00 fps`, drift `+2.42%`) | Replay stream honors recorded `t_start_s` cadence | `artifacts/final_audit/empirical_metrics.json -> phase2_ws_timing.speeds["1x"]` |
| **Docker `--memory=512m` Runtime RSS** | Idle **`292.70 MiB`**, E2E peak **`293.50 MiB`** (`292.60` mean), 5-min fault peak **`294.20 MiB`** (`293.07` steady tail, `OOMKilled=false`), UI perf **`99 / 100`** (`0` a11y violations) | Torch-free NumPy + 8-session cap stays well below Render Free `512 MiB` RAM ceiling | `docs/deployment.md` Sec. 5 (Docker container benchmark) & `README.md` (Lighthouse) |
| **Ghost Channel v2 (`history_hold_conformal`)** | Vib (`K=10`) nRMSE `0.7299` `[0.4971, 1.0081]`, R² `0.4381`, cov90 **`0.8818`**; Aco (`K=5`) nRMSE `0.6487` `[0.5262, 0.7364]`, R² `0.5584`, cov90 **`0.8918`**; Pwr (`K=10`) nRMSE `0.7882` `[0.5678, 0.9343]`, R² `0.3341`, cov90 **`0.8914`** | Best simple baseline adopted after rejecting `stacked_blend` (all 3 Δ 95% CIs overlapped `0`: vib `[-0.150, +0.007]`, aco `[-0.063, +0.088]`, pwr `[-0.083, +0.003]`) | `ml/results/reconstruction_dev.json -> global_runtime_method, modalities.{vibration,acoustic,power}` |
| **Ghost v2 Shift & Gap Bounds (`g=1..25`)** | Lowest per-run cov90: `dataset16` vib `0.6984` (`~0.70`), `dataset18` aco `0.7711`, `dataset27` pwr `0.8163`; gap `g=1->25` aco R² `0.5665 -> -0.0013` | Estimates are useful for short gaps only; marginal 90% coverage drops on shifted runs and stale gaps (`observed=false`) | `ml/results/reconstruction_dev.json -> modalities.*.per_run, gap_length_ablation` |

---

## Verification and hardening

- **Clean-clone proof (`--memory=512m`, `PORT=10000`):** Fresh public clone built from `backend/Dockerfile` without `data/`, `artifacts/`, `.env`, or `torch`; idle RSS `301.2 MiB`, post-E2E `300.3 MiB`, post-chaos `295.5 MiB`, `OOMKilled=false`; clean-clone Playwright E2E `12.66 s` (`~12.7 s`), TTFF `656 ms` desktop / `703 ms` mobile; deployed SHA verified at [`/version`](https://tarang-api-555m.onrender.com/version).
- **Judge-path simulations (`desktop`, `390×844` mobile, `Slow 3G`, `double-click`, `two-tabs`, `40 s backend asleep`):** All 6 pass the 4-step demo + `404` route with `0` console/page errors, `0 px` overflow, and `0` serious/critical `axe-core` violations; honest `"Backend waking up"` banner transitions automatically back to `"WS Stream Active"`.
- **Chaos:** `15` rapid WebSocket storm cycles + `50/50` precomputed inject/reconnect cycles with `0` inferred values marked `observed`; invalid JSON `422`, oversized body (`>16 KB`) `413`, unknown run `404`, wrong CORS origin rejected.
- **Security & supply chain:** `npm audit` `0`, `pip-audit` `0`, `bandit -ll` `0` Med/High, git-history regex secret scan `0`, `/docs` & `/openapi.json` `404` in prod, `0` source maps (`*.map`).
- **Tests:** `114` backend pytest, `36` frontend Vitest, `58` security/chaos/contracts/leakage/DoD/E2E.

These checks prove robustness and honest labelling, not classification accuracy.

---

## 2. Detailed DEV Breakdown (No Retraining, Existing Artifacts)

### A. Per-Run Macro-F1 (`E1`–`E4`, `seed=42` OOF, `ml/results/tarang_e1_e4_dev.json`)
| Run ID | Windows | Present Classes | `E1` Clean Macro-F1 | `E2` Vib Drop Macro-F1 | `E3` Aco Noise Macro-F1 | `E4` Pwr Drop Macro-F1 |
|---|---:|---|---:|---:|---:|---:|
| `dataset1` | `108` | `['abnormal']` | `0.0997` | `0.0813` | `0.1294` | `0.1333` |
| `dataset16` | `82` | `['abnormal', 'normal']` | `0.5061` | `0.5389` | `0.3210` | `0.5120` |
| `dataset17` | `15` | `['abnormal', 'normal']` | `0.6188` | `0.5562` | `0.6188` | `0.6188` |
| `dataset18` | `13` | `['abnormal', 'normal']` | `0.4697` | `0.2899` | `0.6667` | `0.4697` |
| `dataset19` | `44` | `['normal']` | `0.3256` | `0.3256` | `0.1333` | `0.3216` |
| `dataset2` | `89` | `['defective_tool']` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `dataset26` | `185` | `['abnormal', 'defective_tool']` | `0.2653` | `0.3895` | `0.2439` | `0.2586` |
| `dataset27` | `179` | `['abnormal', 'normal']` | `0.4331` | `0.5382` | `0.2829` | `0.4171` |
| `dataset3` | `84` | `['defective_tool']` | `0.0230` | `0.2908` | `0.0000` | `0.0155` |
| **Pooled / Run-Cluster 95% CI** | **`799`** | All 3 classes | `0.3398` (`[0.1977, 0.4669]`) | `0.5281` (`[0.2973, 0.6947]`) | `0.2559` (`[0.1865, 0.3348]`) | `0.3402` (`[0.2088, 0.4636]`) |

### B. Selective Risk-Coverage vs. Random Abstention (`ml/results/trust_calibration_dev.json -> risk_coverage_e1_e4`)
| Coverage | Confidence Curve Risk | Sensor Health Curve Risk | Mahalanobis OOD Risk | `random_1000_draws` Mean Risk (`95% CI`) |
|---:|---:|---:|---:|---|
| `0.10` (`0.1001`) | `0.8281` *(worse than random)* | `0.6719` | `0.4781` | `0.6269` (`[0.5750, 0.6781]`) |
| `0.30` (`0.3001`) | `0.6350` | `0.6882` | `0.5704` | `0.6279` (`[0.6027, 0.6528]`) |
| `0.50` (`0.5000`) | `0.5882` | `0.6283` | `0.5488` | `0.6274` (`[0.6108, 0.6439]`) |
| `0.75` (`0.7500`) | `0.6145` | `0.5795` | `0.5795` | `0.6274` (`[0.6179, 0.6366]`) |
| `1.00` (`1.0000`) | `0.6273` | `0.6273` | `0.6273` | `0.6273` (`[0.6273, 0.6273]`) |

*(And in `ml/results/experiments/E1.json` & `E3.json` 5-seed evaluation: `E1` `TARANG` selective risk at `0.9950` coverage is `0.6294` vs `UniformRandomNull` `0.6670`, whereas `E3` `TARANG` selective risk at `0.7297` coverage is `0.7640` vs `UniformRandomNull` `0.6670`.)*

### C. System-Level Rule `(a)` Abstention Precision & Recall on DEV (`E1` Clean vs `E5` Dual Fault)
- **Clean Scenario (`E1`, should NOT abstain, `5 × 799 = 3,995` seed-windows):** `coverage = 0.9950` -> false abstention rate **`0.50%`** (`~4.0` windows per `799`-window pass).
- **Dual-Fault Scenario (`E5`, vibration + acoustic noise, SHOULD abstain, `3,995` seed-windows):** `coverage = 0.0000` -> dual-fault abstention **recall = `100.00%`**, balanced `E1`-vs-`E5` abstention **precision = `99.50%`**.
- **Single-Fault Scenarios (`E3` acoustic, `E4` power — `2` healthy sensors left):** abstention rates `27.03%` (`E3`) and `2.75%` (`E4`).
- **Window-Level Modality Fault Precision (`replay_32pt` sweep, synthetic positive prevalence `97.1%`):** Vibration `99.86%` (`21,095 / 21,124`), Acoustic `99.96%` (`27,964 / 27,975`), Power `99.91%` (`23,047 / 23,068`).

---

## 3. Strict "Do Not Claim" List

1. **Do NOT claim accurate machine-state classification or beating `B4_mask_aware`:** `E1` `TARANG` Macro-F1 (`0.3511`) trails `B4_mask_aware` (`0.3771`) and overlaps `UniformRandomNull` (`0.3316`); `defective_tool` collapses on unseen runs (`0.0000` on `dataset2`, `0.0230` on `dataset3`).
2. **Do NOT claim calibrated confidence or uncertainty ranks prediction errors:** Nested temperatures hit the `~10.0` ceiling (`E1` ECE `0.0777` vs `0.0517` UniformNull / `0.0000` StratifiedNull), and error-prediction AUROC (`0.5075`, CI `[0.3600, 0.7130]`) overlaps `0.50`.
3. **Do NOT claim waveform/signal reconstruction or Ghost Channel runtime imputation as observed telemetry:** Ghost Channel v2 (`history_hold_conformal`) computes temporary window feature estimates + 90% conformal bounds (`observed=false, inferred=true`); Ghost v1 embeddings and Ghost v2 cross-modal `stacked_blend` both failed baseline CI gates and were rejected.
4. **Do NOT claim `E2` improvement (`0.5212` F1 / `1.4944` retention) proves fault resilience:** Removing vibration merely removes cross-run accelerometer distribution shift.
5. **Do NOT claim any sealed test-set (`dataset4`, `dataset5`) results:** Test evaluation has not been executed and outer test runs remain sealed.
