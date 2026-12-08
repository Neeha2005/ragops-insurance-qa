"""Ingestion worker (offline pipeline).

Consumes jobs from the Redis queue, so any number of workers can run in
parallel (`--scale ingestion-worker=N`) and ingestion never blocks the online
pipeline. For each document:

  parse (text layer or OCR) -> clean -> token chunking -> embed (batched,
  via the embedding service) -> upsert into Qdrant with metadata

Duplicate prevention: SHA-256 of file bytes; if a document with the same hash
is already in the collection the job is skipped. Point IDs are deterministic
(uuid5 of hash + chunk params + index) so retries are idempotent.
Versioning: a new version of a document with the same name replaces the old
points only after the new ones are written (no window with missing data).
Failures are logged and recorded on the job; the worker keeps running.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import time
import uuid

import httpx
from prometheus_client import start_http_server
from qdrant_client import models
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ragcommon.logging import request_id_var, setup_logging
from ragcommon.metrics import ERRORS, INGEST_CHUNKS, INGEST_DOCS, INGEST_LATENCY, INGEST_PAGES, QUEUE_DEPTH, STAGE_LATENCY
from ragcommon.qdrant import QdrantPool

from . import jobs
from .chunking import chunk_pages
from .parsing import InvalidDocument, load_document

SERVICE = "ingestion-worker"
log = setup_logging(SERVICE)

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://lb/embedding")
BATCH = int(os.getenv("EMBED_BATCH_SIZE", "32"))
NAMESPACE = uuid.UUID("6f1c8a52-3b0e-4d5f-9a63-2f0d7b1e9c11")

_running = True


def _stop(*_):
    global _running
    _running = False


@retry(stop=stop_after_attempt(8), wait=wait_exponential(multiplier=0.5, max=10), retry=retry_if_exception_type(httpx.HTTPError), reraise=True)
def embed_batch(http: httpx.Client, texts: list[str]) -> list[list[float]]:
    r = http.post(f"{EMBEDDING_URL}/embed", json={"texts": texts, "kind": "passage"}, headers={"X-Request-ID": request_id_var.get()})
    r.raise_for_status()
    data = r.json()
    if "vectors" not in data:  # wrong upstream answered: treat as transient
        raise httpx.HTTPError(f"unexpected embedding response: {str(data)[:120]}")
    return data["vectors"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def process(job: dict, pool: QdrantPool, http: httpx.Client, r) -> dict:
    path, name, coll = job["path"], job["doc_name"], job["collection"]
    chunk_size, overlap = int(job["chunk_size"]), float(job["overlap"])
    if not os.path.exists(path):
        raise InvalidDocument("file not found")
    doc_hash = sha256_file(path)
    doc_id = hashlib.sha1(name.encode()).hexdigest()[:12]

    # Cross-worker lock so two workers never index the same file concurrently
    lock_key = f"ingest:lock:{coll}:{doc_hash}"
    if not r.set(lock_key, job["job_id"], nx=True, ex=900):
        return {"status": "duplicate", "reason": "same document is being indexed by another worker"}
    try:
        dim_probe = embed_batch(http, ["probe"])
        pool.ensure_collection(coll, len(dim_probe[0]))
        existing = pool.call(lambda c: c.count(coll, count_filter=models.Filter(must=[models.FieldCondition(key="doc_hash", match=models.MatchValue(value=doc_hash))]), exact=True).count)
        if existing > 0:
            log.info("duplicate document skipped", extra={"doc_name": name, "doc_hash": doc_hash[:12], "collection": coll})
            return {"status": "duplicate", "reason": f"already indexed ({existing} chunks)", "doc_hash": doc_hash}

        t = time.perf_counter()
        pages = load_document(path)
        for p in pages:
            INGEST_PAGES.labels(p.method).inc()
        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise InvalidDocument("document produced no chunks")
        parse_s = time.perf_counter() - t

        version = int(time.time())
        t = time.perf_counter()
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start : start + BATCH]
            vectors = embed_batch(http, [c.text for c in batch])
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(NAMESPACE, f"{doc_hash}:{chunk_size}:{overlap}:{c.index}")),
                    vector=v,
                    payload={
                        "text": c.text, "doc_id": doc_id, "doc_name": name, "doc_hash": doc_hash,
                        "page": c.page, "section": c.section, "chunk_index": c.index, "n_tokens": c.n_tokens,
                        "chunk_size": chunk_size, "overlap": overlap, "version": version,
                        "ocr": any(p.method == "ocr" and p.number == c.page for p in pages),
                    },
                )
                for c, v in zip(batch, vectors)
            ]
            pool.call(lambda cl: cl.upsert(coll, points=points, wait=True))
            INGEST_CHUNKS.inc(len(points))
        index_s = time.perf_counter() - t
        STAGE_LATENCY.labels("ingest_embed_index").observe(index_s)

        # Versioning: remove chunks of older versions of the same document name.
        removed = pool.call(
            lambda cl: cl.count(coll, count_filter=models.Filter(
                must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=name))],
                must_not=[models.FieldCondition(key="doc_hash", match=models.MatchValue(value=doc_hash))],
            ), exact=True).count
        )
        if removed:
            pool.call(lambda cl: cl.delete(coll, points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=name))],
                must_not=[models.FieldCondition(key="doc_hash", match=models.MatchValue(value=doc_hash))],
            ))))
            log.info("replaced previous document version", extra={"doc_name": name, "removed_chunks": removed})
        return {
            "status": "indexed", "doc_hash": doc_hash, "pages": len(pages), "ocr_pages": sum(p.method == "ocr" for p in pages),
            "chunks": len(chunks), "parse_s": round(parse_s, 2), "embed_index_s": round(index_s, 2), "replaced_chunks": removed,
        }
    finally:
        r.delete(lock_key)


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    start_http_server(int(os.getenv("METRICS_PORT", "9100")))
    r = jobs.client()
    pool = QdrantPool(timeout=30)
    http = httpx.Client(timeout=httpx.Timeout(60, connect=3))
    log.info("worker started", extra={"embedding_url": EMBEDDING_URL, "qdrant": pool.urls})
    # Don't take jobs until the embedding service answers through the LB.
    for _ in range(60):
        try:
            if http.get(f"{EMBEDDING_URL}/health", timeout=3).json().get("service") == "embedding":
                break
        except Exception:  # noqa: BLE001
            pass
        log.info("waiting for embedding service")
        time.sleep(2)
    while _running:
        try:
            QUEUE_DEPTH.set(r.llen(jobs.QUEUE))
            item = r.blpop(jobs.QUEUE, timeout=2)
        except Exception as e:  # redis down -> back off, don't crash
            log.error("queue unavailable", extra={"error": str(e)[:200]})
            time.sleep(2)
            continue
        if not item:
            continue
        job = json.loads(item[1])
        token = request_id_var.set(f"ingest-{job['job_id']}")
        jobs.set_status(r, job["job_id"], "processing", worker=os.getenv("HOSTNAME", "?"))
        t = time.perf_counter()
        try:
            result = process(job, pool, http, r)
            INGEST_DOCS.labels(result["status"]).inc()
            jobs.set_status(r, job["job_id"], result["status"], result=result)
            log.info("ingestion job finished", extra={"doc_name": job["doc_name"], **result, "duration_s": round(time.perf_counter() - t, 2)})
        except InvalidDocument as e:
            INGEST_DOCS.labels("invalid").inc()
            ERRORS.labels(SERVICE, "invalid_document").inc()
            jobs.set_status(r, job["job_id"], "failed", error=f"invalid document: {e}")
            log.error("invalid document rejected", extra={"doc_name": job["doc_name"], "error": str(e)})
        except Exception as e:  # noqa: BLE001 - never let one document kill the worker
            INGEST_DOCS.labels("error").inc()
            ERRORS.labels(SERVICE, "ingestion_failed").inc()
            jobs.set_status(r, job["job_id"], "failed", error=f"{type(e).__name__}: {str(e)[:300]}")
            log.exception("ingestion job failed", extra={"doc_name": job["doc_name"]})
        finally:
            INGEST_LATENCY.observe(time.perf_counter() - t)
            request_id_var.reset(token)
    log.info("worker stopped")


if __name__ == "__main__":
    main()
