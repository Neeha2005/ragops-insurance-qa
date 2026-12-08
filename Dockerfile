# syntax=docker/dockerfile:1
# Single image for every Python service (gateway, retrieval, embedding,
# generation, ingestion-api, ingestion-worker). Each service only differs by
# its command in docker-compose.yml, so dependencies and the model are
# downloaded and stored once. CPU-only: ONNX Runtime, no PyTorch/CUDA.
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/common FASTEMBED_CACHE_PATH=/models TOKENIZER_PATH=/models/tokenizer.json

# Tesseract OCR: 3 of the 5 policy PDFs are scanned images without a text layer.
ARG INSTALL_OCR=1
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    if [ "$INSTALL_OCR" = "1" ]; then rm -f /etc/apt/apt.conf.d/docker-clean && apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng; fi

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r /tmp/requirements.txt

# Bake the embedding model (~70 MB quantized ONNX) into the image, and reuse its
# tokenizer for token-based chunking (no second download).
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG PRELOAD_MODEL=1
COPY scripts/preload_models.py /tmp/preload_models.py
RUN mkdir -p /models && if [ "$PRELOAD_MODEL" = "1" ]; then python /tmp/preload_models.py "${EMBEDDING_MODEL}"; fi
# Optional cross-encoder reranker (~80 MB). Off by default; when off it is
# downloaded lazily on the first `rerank: true` request.
ARG PRELOAD_RERANKER=0
RUN mkdir -p /rerank-cache && if [ "$PRELOAD_RERANKER" = "1" ]; then python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/rerank-cache')"; fi

COPY common/ragcommon /opt/common/ragcommon
COPY services /app/services
RUN useradd -m app && mkdir -p /data/uploads /data/raw && chown -R app /app /models /data /rerank-cache
USER app
WORKDIR /app
EXPOSE 8000 9100
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:'+os.getenv('HEALTH_PORT','8000')+os.getenv('HEALTH_PATH','/health'),timeout=2).status==200 else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/services/gateway"]
