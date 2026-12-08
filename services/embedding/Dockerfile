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
COPY services/embedding/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r requirements.txt
# Bake the model into the image so replicas start fast and offline.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG PRELOAD_MODEL=1
RUN if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/models')"; fi
COPY services/embedding/app.py .
RUN mkdir -p /models && useradd -m app && chown -R app /models /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
