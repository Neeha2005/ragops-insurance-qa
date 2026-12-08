ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FASTEMBED_CACHE_PATH=/models
WORKDIR /app
COPY common /opt/common
RUN pip install /opt/common
COPY services/retrieval/requirements.txt .
RUN pip install -r requirements.txt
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
