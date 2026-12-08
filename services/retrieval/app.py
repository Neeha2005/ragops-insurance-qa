"""Retrieval service: query -> embedding -> Qdrant top-k search (-> optional
cross-encoder reranking). Stateless and horizontally scalable.

Redis is used (optionally) as an embedding cache and retrieval cache.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from ragcommon.logging import setup_logging
from ragcommon.metrics import CACHE, ERRORS, RETRIEVED_CHUNKS, STAGE_LATENCY, TOP_SCORE
from ragcommon.qdrant import QdrantPool
from ragcommon.web import ServiceClient, instrument

SERVICE = "retrieval"
log = setup_logging(SERVICE)

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://lb/embedding")
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "policies")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["embed"] = ServiceClient(EMBEDDING_URL, timeout=float(os.getenv("EMBED_TIMEOUT", "10")))
    state["qdrant"] = QdrantPool()
    state["redis"] = aioredis.from_url(REDIS_URL, socket_timeout=0.5, socket_connect_timeout=0.5) if CACHE_ENABLED else None
    yield
    await state["embed"].aclose()


app = FastAPI(title="Retrieval Service", version="1.0", lifespan=lifespan)
instrument(app, SERVICE)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)
    collection: str = DEFAULT_COLLECTION
    rerank: bool = False
    use_cache: bool = True


class Chunk(BaseModel):
    id: str
    score: float
    text: str
    doc_id: str
    doc_name: str
    page: int | None = None
    section: str | None = None
    chunk_index: int | None = None


class RetrieveResponse(BaseModel):
    chunks: list[Chunk]
    timings_ms: dict[str, float]
    cached: bool = False


async def _cache_get(key: str):
    r = state["redis"]
    if r is None:
        return None
    try:
        v = await r.get(key)
        CACHE.labels(key.split(":")[0], "hit" if v else "miss").inc()
        return json.loads(v) if v else None
    except Exception:  # cache is best effort
        CACHE.labels(key.split(":")[0], "error").inc()
        return None


async def _cache_set(key: str, value) -> None:
    r = state["redis"]
    if r is None:
        return
    try:
        await r.set(key, json.dumps(value), ex=CACHE_TTL)
    except Exception:
        pass


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    qhash = hashlib.sha256(req.query.strip().lower().encode()).hexdigest()[:32]
    rkey = f"retrieval:{req.collection}:{req.top_k}:{int(req.rerank)}:{qhash}"
    if req.use_cache and (hit := await _cache_get(rkey)):
        return RetrieveResponse(chunks=[Chunk(**c) for c in hit], timings_ms={"total": round((time.perf_counter() - t0) * 1000, 2)}, cached=True)

    # 1) query embedding (cached)
    ekey = f"embedding:{qhash}"
    vector = await _cache_get(ekey) if req.use_cache else None
    t = time.perf_counter()
    if vector is None:
        try:
            resp = await state["embed"].post_json("/embed", {"texts": [req.query], "kind": "query"})
        except Exception as e:
            ERRORS.labels(SERVICE, "embedding_unavailable").inc()
            log.error("embedding call failed", extra={"error": str(e)[:200]})
            raise HTTPException(503, "embedding service unavailable") from e
        vector = resp["vectors"][0]
        await _cache_set(ekey, vector)
    timings["embed"] = (time.perf_counter() - t) * 1000

    # 2) vector search
    limit = max(req.top_k, RERANK_CANDIDATES) if req.rerank else req.top_k
    t = time.perf_counter()
    try:
        res = await run_in_threadpool(
            state["qdrant"].call,
            lambda c: c.query_points(
                collection_name=req.collection,
                query=vector,
                limit=limit,
                with_payload=True,
                search_params=models.SearchParams(hnsw_ef=128),
            ).points,
        )
    except UnexpectedResponse as e:
        if e.status_code == 404:
            raise HTTPException(404, f"collection '{req.collection}' not found") from e
        ERRORS.labels(SERVICE, "qdrant_unavailable").inc()
        log.error("qdrant search failed", extra={"error": str(e)[:200], "collection": req.collection})
        raise HTTPException(503, "vector database unavailable") from e
    except Exception as e:
        ERRORS.labels(SERVICE, "qdrant_unavailable").inc()
        log.error("qdrant search failed", extra={"error": str(e)[:200], "collection": req.collection})
        raise HTTPException(503, "vector database unavailable") from e
    search_s = time.perf_counter() - t
    STAGE_LATENCY.labels("qdrant_search").observe(search_s)
    timings["qdrant_search"] = search_s * 1000

    chunks = [
        Chunk(
            id=str(p.id),
            score=float(p.score),
            text=p.payload.get("text", ""),
            doc_id=p.payload.get("doc_id", ""),
            doc_name=p.payload.get("doc_name", ""),
            page=p.payload.get("page"),
            section=p.payload.get("section"),
            chunk_index=p.payload.get("chunk_index"),
        )
        for p in res
    ]

    # 3) optional cross-encoder reranking (runs in the embedding service)
    if req.rerank and chunks:
        t = time.perf_counter()
        try:
            rr = await state["embed"].post_json("/rerank", {"query": req.query, "documents": [c.text for c in chunks]})
            scores = rr["scores"]
            # keep the dense similarity as `score` (used for abstention); order by cross-encoder
            order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
            chunks = [chunks[i] for i in order[: req.top_k]]
        except Exception as e:  # degrade gracefully to dense ranking
            ERRORS.labels(SERVICE, "rerank_failed").inc()
            log.warning("rerank failed, using dense order", extra={"error": str(e)[:200]})
            chunks = chunks[: req.top_k]
        timings["rerank"] = (time.perf_counter() - t) * 1000

    total = time.perf_counter() - t0
    STAGE_LATENCY.labels("retrieval_total").observe(total)
    timings["total"] = total * 1000
    RETRIEVED_CHUNKS.observe(len(chunks))
    if chunks:
        TOP_SCORE.observe(max(c.score for c in chunks))
    log.info(
        "retrieved",
        extra={
            "collection": req.collection,
            "top_k": req.top_k,
            "rerank": req.rerank,
            "retrieved_doc_ids": [f"{c.doc_id}#p{c.page}" for c in chunks],
            "top_score": round(max((c.score for c in chunks), default=0.0), 4),
            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
        },
    )
    await _cache_set(rkey, [c.model_dump() for c in chunks])
    return RetrieveResponse(chunks=chunks, timings_ms={k: round(v, 2) for k, v in timings.items()})


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE, "replica": os.getenv("HOSTNAME")}


@app.get("/ready")
async def ready() -> dict:
    nodes = await run_in_threadpool(state["qdrant"].health)
    emb = await state["embed"].get_ok("/health")
    ok = emb and any(n["ok"] for n in nodes)
    if not ok:
        raise HTTPException(503, {"embedding": emb, "qdrant": nodes})
    return {"embedding": emb, "qdrant": nodes}
