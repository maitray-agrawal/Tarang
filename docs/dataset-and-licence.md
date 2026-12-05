# TARANG — Dataset Attribution, Splits & Licensing

## 1. Dual Licensing (Code vs. Dataset)

- **Software Code (`LICENSE`)**: MIT License, Copyright (c) 2026 **Maitray Agrawal**. Applies to all original Python, TypeScript/React, infrastructure, and documentation files authored for TARANG.
- **Benchmark Dataset (`NOTICE` & Citation)**: Derived benchmark data (`backend/demo_data/`) and experimental runs come from the **Multi-Sensor for Metal-Milling Anomaly (MSM)** dataset (`imi_vm20i`), which remains under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)** and is **not** re-licensed under MIT.

## 2. Source Dataset (`imi_vm20i`, CC BY 4.0)

- **Source & Citation:** Kaggle [`manufuturetoday/multi-sensor-for-metal-milling-anomaly`](https://www.kaggle.com/datasets/manufuturetoday/multi-sensor-for-metal-milling-anomaly) (`imi_vm20i`, **CC BY 4.0** license — `https://creativecommons.org/licenses/by/4.0/`).
- **Physical Modalities**:
  - **Vibration** (`acc.csv`, `51,200 Hz`, 2-axis accelerometer)
  - **Acoustic** (`s0/s1/s2.wav`, `48,000 Hz`, 3-channel audio)
  - **Electrical Power** (`watt` / `energy` in `mtc.csv`, `~6.85–6.95 Hz`; direct current `AMPERE` is absent on `imi_vm20i`)
- **Auxiliary Context**: **MTConnect** telemetry (`spindle_rpm`, `feed_mm_min`, tool state, axis loads) kept strictly separated from physical fusion (`weight = 0.0`).
- **Windowing Protocol:** `1.0 s` windows with `0.5 s` uniform hop on continuous runs (`dataset3`) and natural sampling gaps (`0.5 s–4.5 s` on `dataset16`).

---

## 2. Leakage-Free Split Governance

- **All splits partition strictly by machining run (`run_id`) — never by random window**, preventing temporal autocorrelation leakage across overlapping `1.0 s` windows.
- **DEV Population (`train + val`, `9` non-empty runs, `n = 799` windows):**
  - `dataset1` (`abnormal`: `108`), `dataset2` (`defective_tool`: `89`), `dataset3` (`defective_tool`: `84` — demo/val), `dataset16` (`normal`: `54`, `abnormal`: `28` — demo/val), `dataset17` (`normal`: `9`, `abnormal`: `6` — demo/train), `dataset18` (`normal`: `10`, `abnormal`: `3`), `dataset19` (`normal`: `44`), `dataset26` (`defective_tool`: `128`, `abnormal`: `57`), `dataset27` (`normal`: `108`, `abnormal`: `71`).
- **Sealed Outer Test Runs (`0` accesses in tuning, fault bank, offline demo, or audit):**
  - `dataset4`, `dataset5` (`n = 169` windows combined) — remain sealed until explicit human `FREEZE APPROVED` promotion signoff.

---

## 3. Clean-Clone Demo Bundles & Disclosures

- **`backend/demo_data/`**: Committed CC BY 4.0 derived DEV subset (`dataset16`, `dataset17`, `dataset3`, `181` windows) + precomputed `fault_bank.parquet` (`793,090` B, `2,896` rows across `8` presets × `{0.5, 1.0}`). Zero `dataset4`/`dataset5` windows.
- **`frontend/public/demo-recording.json`**: Real recorded frames (`109,991` B, `26` frames from `dataset3`, `recording: true`) for offline fallback when the backend is unreachable after `10 s`.
- **Attribution**: See individual package licenses (`FastAPI`, `Pydantic`, `NumPy`, `scikit-learn`, `PyArrow`, `React`, `Vite`, `Plotly.js`, `Tailwind CSS`, `Lucide`).
