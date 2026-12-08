"""Embedding service: turns text into dense vectors with an open-source model.

Stateless, so it scales horizontally (`--scale embedding=N`); Nginx balances
requests across replicas. The model runs on ONNX Runtime through FastEmbed,
which keeps the image small and CPU inference fast.

The same service and model are used by both the offline (ingestion) and the
online (query) pipeline, which guarantees compatible vector spaces.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragcommon.logging import setup_logging
from ragcommon.metrics import EMBED_BATCH, EMBED_TEXTS, ERRORS, STAGE_LATENCY
from ragcommon.web import instrument

SERVICE = "embedding"
log = setup_logging(SERVICE)

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
BACKEND = os.getenv("EMBEDDING_BACKEND", "fastembed")  # fastembed | hash (tests/CI only)
QUERY_PREFIX = os.getenv(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)
MAX_BATCH = int(os.getenv("EMBEDDING_MAX_BATCH", "128"))
HASH_DIM = 384


class _HashEmbedder:
    """Deterministic bag-of-words hashing embedder. Used only in CI and unit
    tests where downloading the real model is not possible."""

    dim = HASH_DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out


class _FastEmbedder:
    def __init__(self, name: str) -> None:
        from fastembed import TextEmbedding

        cache = os.getenv("FASTEMBED_CACHE_PATH", "/models")
        self.model = TextEmbedding(model_name=name, cache_dir=cache, threads=int(os.getenv("EMBED_THREADS", "2")))
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]


embedder = _HashEmbedder() if BACKEND == "hash" else _FastEmbedder(MODEL_NAME)
log.info("embedding model loaded", extra={"model": MODEL_NAME, "backend": BACKEND, "dim": embedder.dim})

app = FastAPI(title="Embedding Service", version="1.0")
instrument(app, SERVICE)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    kind: Literal["query", "passage"] = "passage"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    model: str
    dim: int


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    # Sync endpoint -> FastAPI runs it in a threadpool so CPU work does not
    # block the event loop.
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
    texts = [QUERY_PREFIX + t for t in req.texts] if req.kind == "query" else req.texts
    start = time.perf_counter()
    try:
        vectors = embedder.embed(texts)
    except Exception as e:  # pragma: no cover
        ERRORS.labels(SERVICE, "embed_failed").inc()
        log.exception("embedding failed")
        raise HTTPException(500, "embedding failed") from e
    STAGE_LATENCY.labels("embed").observe(time.perf_counter() - start)
    EMBED_TEXTS.labels(req.kind).inc(len(texts))
    EMBED_BATCH.observe(len(texts))
    return EmbedResponse(vectors=vectors, model=MODEL_NAME, dim=embedder.dim)


RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
_reranker = None


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(..., min_length=1, max_length=100)


@app.post("/rerank")
def rerank(req: RerankRequest) -> dict:
    """Cross-encoder relevance scores (one per document). The model is loaded
    on first use (downloaded if it was not baked into the image)."""
    global _reranker
    start = time.perf_counter()
    if BACKEND == "hash":
        q = set(req.query.lower().split())
        scores = [len(q & set(d.lower().split())) / (len(q) or 1) for d in req.documents]
    else:
        if _reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _reranker = TextCrossEncoder(model_name=RERANK_MODEL, cache_dir=os.getenv("RERANK_CACHE_PATH", "/rerank-cache"))
            log.info("reranker loaded", extra={"model": RERANK_MODEL})
        scores = [float(x) for x in _reranker.rerank(req.query, req.documents)]
    STAGE_LATENCY.labels("rerank").observe(time.perf_counter() - start)
    return {"scores": scores, "model": RERANK_MODEL}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": SERVICE, "model": MODEL_NAME, "dim": embedder.dim, "replica": os.getenv("HOSTNAME")}
