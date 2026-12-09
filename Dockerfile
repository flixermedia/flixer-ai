FROM python:3.12-slim

ARG APP_VERSION=0.1.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    PORT=8094 \
    APP_VERSION="${APP_VERSION}"

WORKDIR /app

LABEL org.opencontainers.image.version="${APP_VERSION}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY VERSION .
COPY src ./src

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && pip install --no-cache-dir ".[karaoke]" \
    && apt-get purge -y --auto-remove gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 1000 flixer-ai \
    && useradd --system --uid 1000 --gid flixer-ai --home-dir /nonexistent --shell /usr/sbin/nologin flixer-ai \
    && mkdir -p /data/ai/models /data/ai/karaoke \
    && chown -R 1000:1000 /data/ai

USER 1000:1000

EXPOSE 8094

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8094/healthz', timeout=2)"

CMD ["sh", "-c", "uvicorn flixer_ai.main:app --host 0.0.0.0 --port ${PORT:-8094}"]
