# TARANG — Claims Policy & Negative Results

TARANG adheres to strict scientific and engineering honesty across documentation, UI labels, and benchmark reports.

## Binding Rules

1. **No Fake AI, Fake Multimodality, or False Confidence**:
   - Every numerical metric in the UI (`confidence`, `uncertainty`, `weights`, `reliability`, `E1–E7` tables) comes from backend API responses or validated `/demo-recording.json` frames — never hardcoded mock values.
   - Replayed runs are explicitly badged **`REPLAY`** (never `Live`), with synthetic dev fixtures disabled whenever `TARANG_ENV=prod`.
   - While `MODEL_DIR/current` awaits post-freeze promotion, `InferenceService` operates in `"tarang-dataset-availability-only"` mode, displaying `"All physical sensors are observed ... prediction withheld because no calibrated fusion classifier is loaded"` rather than inventing class probabilities.

2. **DEV-Only Reporting & Sealed Test Runs**:
   - All reported tables and calibration statistics are derived exclusively from the **9 DEV runs (`n = 799` windows)**.
   - Outer test runs (`dataset4`, `dataset5`, `n = 169` windows) remain sealed and untouched pending explicit human freeze signoff.

3. **E2 Vibration Dropout Caveat (Cross-Run Domain Shift)**:
   - Under `E2` (vibration modality dropped), TARANG's DEV Macro-F1 rises (`0.3511 -> 0.5212`).
   - This reflects cross-run vibration distribution shift across DEV machining runs rather than genuine fault-tolerance superiority and **must never be framed as improved performance from losing a sensor**.

4. **Headline Fault & Abstention Policy Honesty**:
   - **Headline Demo Fault:** `ACOUSTIC NOISE` (`noise_acoustic`, `E3`: `B1_acoustic` Macro-F1 drops `0.3757 -> 0.1698` while TARANG zeros noisy acoustic weight and stays at `0.2569` Macro-F1, `0.1430` ECE / `0.6964` Brier vs `UniformRandomNull` `0.0517` ECE / `0.6667` Brier and `StratifiedRandomNull` `0.0000` ECE / `0.6620` Brier), followed by a second fault causing intentional abstention (`E5`, `coverage = 0.0`, ECE `0.0888` / Brier `0.6832` vs `UniformRandomNull` `0.0517` / `0.6667` and `StratifiedRandomNull` `0.0000` / `0.6620`), then recovery handshake back to `HEALTHY`.
   - **Calibration Limitation & Temperature Upper Bound:** Across nested CV folds (`7.4409, 7.8685, 5.0044, 9.999995, 9.999994`; `T_deploy = 9.999995`), temperature search hit its upper bound (`~10.0`). On 5-seed DEV evaluation (`DEFECT-11` fixed using nested fold temperatures), TARANG `E1` ECE is `0.0777` / Brier `0.6744` (`trust_calibration_dev.json` single-seed OOF `E1` ECE `0.0594` / Brier `0.6733`; `E1–E4` pooled ECE `0.0898` / Brier `0.6736`), alongside `UniformRandomNull` (`0.0517` ECE / `0.6667` Brier) and `StratifiedRandomNull` (`0.0000` ECE / `0.6620` Brier). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health. TARANG makes **no claim** of better calibration or higher accuracy than baselines.
   - **Abstention Policy (`sensor_health_only`)**: Because calibrated confidence (`AUROC = 0.5075`, 95% CI `[0.3600, 0.7130]`) and Mahalanobis OOD distance (`AUROC = 0.5943`, 95% CI `[0.4844, 0.7448]`) both overlap `0.5` on `E1–E4`, neither error-prediction score was adopted to gate predictions. Only Rule `(a)` (`sensor_health_min = 0.55`, requiring `>= 2` healthy physical modalities) governs runtime abstention.
   - **Honest Negative Results Preserved**:
     - `Ghost Channel Imputation` (`DEFECT-03`): trails healthy mean-embedding baselines; kept disabled.
     - `Ghost Channel v2 Feature Reconstruction` (`ml/results/reconstruction_dev.json`): cross-modal `ridge_cross_modal`, `pls_cross_modal`, and `stacked_blend` all failed to beat simple within-run `running_mean_history` with a 95% run-cluster bootstrap CI excluding zero (vibration Δ `[-0.1500, +0.0072]`, acoustic Δ `[-0.0634, +0.0878]`, power Δ `[-0.0831, +0.0032]`) and were rejected. Runtime adopts the honest baseline **`history_hold_conformal`** (`running_mean_history`, `K=10/5/10`, split-conformal 90% empirical coverage `0.8818` vib / `0.8918` aco / `0.8914` pwr, dropping as low as `0.6984` on shifted runs). It produces temporary feature vectors tagged `observed=false, inferred=true` and **never** reconstructs raw waveforms or marks inferred values observed.
     - `Spindle-Order Spectral Normalization`: `E1` BalAcc `0.3786`, CI `[0.2702, 0.6019]` overlaps uniform null; not adopted.
     - `DEFECT-11` (Resolved): `E1..E5.json` (`E1` ECE `0.0777` / Brier `0.6744`, `E2` `0.2190` / `0.6529`, `E3` `0.1430` / `0.6964`, `E4` `0.0882` / `0.6739`, `E5` `0.0888` / `0.6832` vs `UniformRandomNull` `0.0517` / `0.6667` and `StratifiedRandomNull` `0.0000` / `0.6620`) now scores every DEV fold using strict out-of-fold `nested_fold_temperatures[k]`.
