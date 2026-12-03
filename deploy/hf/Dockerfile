FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TARANG_ENV=prod \
    REPLAY_SOURCE=dataset \
    MODEL_DIR=/app/model_store \
    DATABASE_URL=sqlite:////tmp/tarang.db \
    PORT=7860

WORKDIR /app

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY app ./app
COPY demo_data ./demo_data
COPY model_store ./model_store

RUN groupadd --gid 1000 tarang \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash tarang \
    && chown -R 1000:1000 /app

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=3)"]

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 7860"]
