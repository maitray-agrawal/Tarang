---
title: TARANG
emoji: 📡
sdk: docker
app_port: 7860
pinned: false
---

# TARANG Backend API (Hugging Face Space)

When Sensors Fail, Intelligence Continues.

- **Runtime:** FastAPI + `uvicorn` on port `7860` (`TARANG_ENV=prod`, `REPLAY_SOURCE=dataset`, SQLite at `/tmp/tarang.db`)
- **Bundle:** Derived CC BY 4.0 DEV demo replay bundle (`demo_data/`, `dataset16`, `dataset17`, `dataset3` only) + 32-pt `SignalDNAModel` (`model_store/`)
- **Space configuration:** Set `CORS_ORIGINS` as a Hugging Face Space variable pointing to the deployed Vercel frontend origin.
