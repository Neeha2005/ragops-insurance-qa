# syntax=docker/dockerfile:1
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/opt/common FASTEMBED_CACHE_PATH=/models
WORKDIR /app
# Shared library: install its dependencies, then put the package on PYTHONPATH
# (no local package build -> no extra setuptools download, fewer failure points).
COPY common/requirements.txt /opt/common/requirements.txt
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r /opt/common/requirements.txt
COPY common/ragcommon /opt/common/ragcommon
COPY services/retrieval/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r requirements.txt
# Pre-download the (small, ~80MB) reranker so reranking experiments work offline.
ARG PRELOAD_MODEL=1
RUN mkdir -p /models && if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/models')"; fi
COPY services/retrieval/app.py .
RUN useradd -m app && chown -R app /models /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
