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
   - **Headline Demo Fault:** `ACOUSTIC NOISE` (`noise_acoustic`, `E3`: `B1_acoustic` drops `0.3757 -> 0.1698` while TARANG holds `0.2569` Macro-F1 / `0.1296` ECE vs `0.5040` for `B4_mask_aware`), followed by a second fault causing intentional abstention (`E5`, `coverage = 0.0`), then recovery handshake back to `HEALTHY`.
   - **Abstention Policy (`sensor_health_only`)**: Because calibrated confidence (`AUROC = 0.5075`, 95% CI `[0.3600, 0.7130]`) and Mahalanobis OOD distance (`AUROC = 0.5943`, 95% CI `[0.4844, 0.7448]`) both overlap `0.5` on `E1–E4`, neither error-prediction score was adopted to gate predictions. Only Rule `(a)` (`sensor_health_min = 0.55`, requiring `>= 2` healthy physical modalities) governs runtime abstention.
   - **Honest Negative Results Preserved**:
     - `Ghost Channel Imputation` (`DEFECT-03`): trails healthy mean-embedding baselines; kept disabled.
     - `Spindle-Order Spectral Normalization`: `E1` BalAcc `0.3786`, CI `[0.2702, 0.6019]` overlaps uniform null; not adopted.
     - `DEFECT-11`: `E1..E5.json` reports pooled `deploy_temperature` (`0.0345` `E1` ECE) whereas `trust_calibration_dev.json` reports stricter fold-nested ECE (`0.0594`).
