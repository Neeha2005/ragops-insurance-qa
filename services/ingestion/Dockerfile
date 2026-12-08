# syntax=docker/dockerfile:1
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/opt/common
# Tesseract OCR: 3 of the 5 policy PDFs are scanned images without a text layer.
ARG INSTALL_OCR=1
RUN if [ "$INSTALL_OCR" = "1" ]; then apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*; fi
WORKDIR /app
# Shared library: install its dependencies, then put the package on PYTHONPATH
# (no local package build -> no extra setuptools download, fewer failure points).
COPY common/requirements.txt /opt/common/requirements.txt
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r /opt/common/requirements.txt
COPY common/ragcommon /opt/common/ragcommon
COPY services/ingestion/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked pip install -r requirements.txt
# Same tokenizer as the embedding model -> chunk sizes are in real model tokens.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG PRELOAD_MODEL=1
RUN mkdir -p /models && if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('${EMBEDDING_MODEL}').save('/models/tokenizer.json')"; fi
COPY services/ingestion/ingestion ./ingestion
RUN useradd -m app && mkdir -p /data/uploads && chown -R app /app /data /models
USER app
EXPOSE 8000 9100
CMD ["python", "-m", "ingestion.worker"]
