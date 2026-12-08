"""API gateway: the public entry point of the online pipeline.

POST /query  ->  retrieval service  ->  abstention check  ->  generation service
Returns the answer with source citations, per-stage timings and token usage.

Reliability features: per-replica concurrency limit with 503 + Retry-After
(backpressure), timeouts and bounded retries on downstream calls, graceful
error responses, request-id propagation, optional Redis answer cache.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ragcommon.logging import request_id_var, setup_logging
from ragcommon.metrics import ABSTENTIONS, CACHE, ERRORS, REJECTED, STAGE_LATENCY
from ragcommon.web import ServiceClient, instrument

SERVICE = "gateway"
log = setup_logging(SERVICE)

RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://lb/retrieval")
GENERATION_URL = os.getenv("GENERATION_URL", "http://lb/generation")
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "64"))
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT_SECONDS", "2"))
# Cosine similarity below which retrieved context is considered irrelevant.
SCORE_THRESHOLD = float(os.getenv("ABSTAIN_SCORE_THRESHOLD", "0.55"))
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
ANSWER_CACHE = os.getenv("ANSWER_CACHE_ENABLED", "false").lower() == "true"
ABSTAIN_MESSAGE = (
    "I could not find sufficient information in the UBL Insurers policy documents to answer this question."
)

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["retrieval"] = ServiceClient(RETRIEVAL_URL, timeout=float(os.getenv("RETRIEVAL_TIMEOUT", "15")))
    # LLM calls already retry inside the generation service -> 1 attempt here
    state["generation"] = ServiceClient(GENERATION_URL, timeout=float(os.getenv("GENERATION_TIMEOUT", "60")), attempts=1)
    state["sem"] = asyncio.Semaphore(MAX_INFLIGHT)
    state["redis"] = aioredis.from_url(REDIS_URL, socket_timeout=0.5) if ANSWER_CACHE else None
    yield
    await state["retrieval"].aclose()
    await state["generation"].aclose()


app = FastAPI(
    title="Insurance Policy RAG API",
    version="1.0",
    description="Question answering over UBL Insurers policy wordings with source citations.",
    lifespan=lifespan,
)
instrument(app, SERVICE)


class QueryRequest(BaseModel):
    model_config = {"json_schema_extra": {"examples": [{"question": "Does motor insurance cover damage caused by flooding?"}]}}

    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    collection: str | None = Field(None, description="Override the Qdrant collection (used by experiments)")
    rerank: bool = False
    score_threshold: float | None = Field(None, ge=0, le=1)
    use_cache: bool = True


class Source(BaseModel):
    ref: int
    doc_name: str
    page: int | None
    section: str | None
    score: float
    snippet: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    sources: list[Source]
    contexts: list[str]
    timings_ms: dict[str, float]
    usage: dict[str, int] = {}
    cost_usd: float = 0.0
    model: str | None = None


@app.exception_handler(HTTPException)
async def _http_exc(_: Request, exc: HTTPException):
    headers = getattr(exc, "headers", None)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "request_id": request_id_var.get()},
        headers=headers,
    )


async def _answer(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    payload = {"query": req.question, "top_k": req.top_k, "rerank": req.rerank, "use_cache": req.use_cache}
    if req.collection:
        payload["collection"] = req.collection
    try:
        ret = await state["retrieval"].post_json("/retrieve", payload)
    except httpx.HTTPStatusError as e:
        if 400 <= e.response.status_code < 500:  # client error (e.g. unknown collection): pass it through
            try:
                detail = e.response.json().get("detail", e.response.text)
            except ValueError:
                detail = e.response.text
            raise HTTPException(e.response.status_code, detail) from e
        ERRORS.labels(SERVICE, "retrieval_failed").inc()
        log.error("retrieval failed", extra={"error": str(e)[:200]})
        raise HTTPException(503, "retrieval unavailable, please retry", headers={"Retry-After": "2"}) from e
    except Exception as e:
        ERRORS.labels(SERVICE, "retrieval_failed").inc()
        log.error("retrieval failed", extra={"error": str(e)[:200]})
        raise HTTPException(503, "retrieval unavailable, please retry", headers={"Retry-After": "2"}) from e
    timings["retrieval"] = ret["timings_ms"].get("total", 0.0)
    timings["embed"] = ret["timings_ms"].get("embed", 0.0)
    timings["qdrant_search"] = ret["timings_ms"].get("qdrant_search", 0.0)
    chunks = ret["chunks"]
    threshold = req.score_threshold if req.score_threshold is not None else SCORE_THRESHOLD
    relevant = [c for c in chunks if c["score"] >= threshold]

    sources = [
        Source(ref=i, doc_name=c["doc_name"], page=c.get("page"), section=c.get("section"), score=round(c["score"], 4), snippet=c["text"][:240])
        for i, c in enumerate(relevant, 1)
    ]

    if not relevant:
        ABSTENTIONS.labels("low_retrieval_score").inc()
        timings["total"] = (time.perf_counter() - t0) * 1000
        STAGE_LATENCY.labels("end_to_end").observe(timings["total"] / 1000)
        log.info("abstained", extra={"reason": "low_retrieval_score", "top_score": max((c["score"] for c in chunks), default=0)})
        return QueryResponse(
            request_id=request_id_var.get(), question=req.question, answer=ABSTAIN_MESSAGE, abstained=True,
            abstain_reason="no sufficiently relevant context retrieved", sources=[], contexts=[c["text"] for c in chunks], timings_ms=timings,
        )

    try:
        gen = await state["generation"].post_json(
            "/generate",
            {"question": req.question, "contexts": [{k: c.get(k) for k in ("text", "doc_name", "page", "section")} for c in relevant]},
        )
    except Exception as e:
        ERRORS.labels(SERVICE, "generation_failed").inc()
        log.error("generation failed", extra={"error": str(e)[:200]})
        raise HTTPException(
            503, "answer generation temporarily unavailable (LLM API error), please retry", headers={"Retry-After": "5"}
        ) from e
    timings["llm"] = gen["latency_ms"]
    timings["total"] = (time.perf_counter() - t0) * 1000
    STAGE_LATENCY.labels("end_to_end").observe(timings["total"] / 1000)

    if gen["abstained"]:
        ABSTENTIONS.labels("llm_insufficient_context").inc()
        answer, reason = ABSTAIN_MESSAGE, "LLM judged the retrieved context insufficient"
        cited_sources = []
    else:
        answer, reason = gen["answer"], None
        cited = set(gen["cited"])
        cited_sources = [s for s in sources if s.ref in cited] or sources
    log.info(
        "answered",
        extra={
            "abstained": gen["abstained"],
            "retrieved_doc_ids": [f'{c["doc_id"]}#p{c.get("page")}' for c in relevant],
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
            "usage": gen["usage"],
        },
    )
    return QueryResponse(
        request_id=request_id_var.get(), question=req.question, answer=answer, abstained=gen["abstained"], abstain_reason=reason,
        sources=cited_sources, contexts=[c["text"] for c in relevant], timings_ms={k: round(v, 2) for k, v in timings.items()},
        usage=gen["usage"], cost_usd=gen["cost_usd"], model=gen["model"],
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    sem: asyncio.Semaphore = state["sem"]
    # Backpressure: wait briefly for a slot, otherwise shed load with 503.
    try:
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        REJECTED.labels(SERVICE).inc()
        log.warning("backpressure: rejecting request", extra={"max_inflight": MAX_INFLIGHT})
        raise HTTPException(503, "server busy, please retry", headers={"Retry-After": "1"})
    try:
        key = None
        if state["redis"] is not None and req.use_cache:
            key = "answer:" + hashlib.sha256(req.model_dump_json().lower().encode()).hexdigest()[:32]
            try:
                if (hit := await state["redis"].get(key)):
                    CACHE.labels("answer", "hit").inc()
                    data = json.loads(hit)
                    data["request_id"] = request_id_var.get()
                    return QueryResponse(**data)
                CACHE.labels("answer", "miss").inc()
            except Exception:
                key = None
        resp = await _answer(req)
        if key and not resp.abstained:
            try:
                await state["redis"].set(key, resp.model_dump_json(), ex=3600)
            except Exception:
                pass
        return resp
    finally:
        sem.release()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE, "replica": os.getenv("HOSTNAME")}


@app.get("/ready")
async def ready() -> dict:
    r = await state["retrieval"].get_ok("/health")
    g = await state["generation"].get_ok("/health")
    if not (r and g):
        raise HTTPException(503, {"retrieval": r, "generation": g})
    return {"retrieval": r, "generation": g}
