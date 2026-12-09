FROM python:3.12-slim

ARG APP_VERSION=0.1.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    PORT=8094 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    APP_VERSION="${APP_VERSION}"

WORKDIR /app

LABEL org.opencontainers.image.version="${APP_VERSION}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml VERSION ./

ARG TARGETARCH

# Install CPU-only dependencies in their own cached layer before copying src/.
# GPU libraries (onnxruntime-gpu, CUDA torch) are installed on demand into /data/ai/gpu-libs.
RUN mkdir -p src/flixer_ai \
    && touch src/flixer_ai/__init__.py \
    && apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ cmake libc6-dev \
    && if [ "$TARGETARCH" = "amd64" ]; then \
         pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu; \
       fi \
    && pip install --no-cache-dir --prefer-binary ".[karaoke,radio,lyrics]" \
    && apt-get purge -y --auto-remove gcc g++ cmake libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY src ./src

RUN pip install --no-cache-dir --no-deps --force-reinstall .

RUN groupadd --system --gid 1000 flixer-ai \
    && useradd --system --uid 1000 --gid flixer-ai --home-dir /nonexistent --shell /usr/sbin/nologin flixer-ai \
    && mkdir -p /data/ai/models /data/ai/karaoke \
    && chown -R 1000:1000 /data/ai

USER 1000:1000
ENV NUMBA_CACHE_DIR=/tmp/numba_cache

EXPOSE 8094

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8094/healthz', timeout=2)"

CMD ["sh", "-c", "uvicorn flixer_ai.main:app --host 0.0.0.0 --port ${PORT:-8094}"]
