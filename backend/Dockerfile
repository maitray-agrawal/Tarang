FROM python:3.11-slim

ARG GIT_SHA=unknown
ARG BUILD_TIME=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    TARANG_ENV=prod \
    REPLAY_SOURCE=dataset \
    MODEL_DIR=/app/model_store \
    DATABASE_URL=sqlite:////tmp/tarang.db \
    PORT=10000 \
    GIT_SHA=${GIT_SHA} \
    BUILD_TIME=${BUILD_TIME}

WORKDIR /app

COPY backend/requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY backend/app ./app
COPY backend/demo_data ./demo_data
COPY backend/model_store ./model_store

RUN groupadd --gid 1000 tarang \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash tarang \
    && chown -R tarang:tarang /app

USER tarang

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('PORT', '10000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"]

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
