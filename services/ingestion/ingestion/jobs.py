"""Redis-backed job queue shared by the ingestion API and workers."""
from __future__ import annotations

import json
import os
import time
import uuid

import redis

QUEUE = "ingest:queue"
JOB_PREFIX = "ingest:job:"
RECENT = "ingest:recent"


def client() -> redis.Redis:
    return redis.Redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)


def enqueue(r: redis.Redis, path: str, doc_name: str, collection: str, chunk_size: int, overlap: float) -> str:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id, "path": path, "doc_name": doc_name, "collection": collection,
        "chunk_size": chunk_size, "overlap": overlap, "enqueued_at": time.time(),
    }
    r.hset(JOB_PREFIX + job_id, mapping={"status": "queued", "doc_name": doc_name, "collection": collection, "enqueued_at": job["enqueued_at"]})
    r.expire(JOB_PREFIX + job_id, 7 * 24 * 3600)
    r.lpush(RECENT, job_id)
    r.ltrim(RECENT, 0, 499)
    r.rpush(QUEUE, json.dumps(job))
    return job_id


def set_status(r: redis.Redis, job_id: str, status: str, **fields) -> None:
    r.hset(JOB_PREFIX + job_id, mapping={"status": status, "updated_at": time.time(), **{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in fields.items()}})


def get(r: redis.Redis, job_id: str) -> dict | None:
    d = r.hgetall(JOB_PREFIX + job_id)
    return d or None
