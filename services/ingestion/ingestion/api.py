"""Ingestion API (offline pipeline entry point).

Accepts uploads or a directory scan, stores files on the shared volume and
enqueues jobs for the workers. Returns immediately (asynchronous ingestion).
"""
from __future__ import annotations

import glob
import os
import re

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from ragcommon.logging import setup_logging
from ragcommon.metrics import QUEUE_DEPTH
from ragcommon.web import instrument

from . import jobs

SERVICE = "ingestion-api"
log = setup_logging(SERVICE)
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/data/uploads")
RAW_DIR = os.getenv("RAW_DIR", "/data/raw")
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "policies")
DEFAULT_CHUNK = int(os.getenv("CHUNK_SIZE", "512"))
DEFAULT_OVERLAP = float(os.getenv("CHUNK_OVERLAP", "0.1"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

app = FastAPI(title="Ingestion API", version="1.0")
instrument(app, SERVICE)
r = jobs.client()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(name))[:150] or "upload"


@app.post("/documents", status_code=202)
async def upload(
    file: UploadFile = File(...),
    collection: str = Form(DEFAULT_COLLECTION),
    chunk_size: int = Form(DEFAULT_CHUNK),
    overlap: float = Form(DEFAULT_OVERLAP),
) -> dict:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    name = _safe(file.filename or "upload")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(data)
    job_id = jobs.enqueue(r, path, name, collection, chunk_size, overlap)
    log.info("document enqueued", extra={"doc_name": name, "job_id": job_id, "bytes": len(data), "collection": collection})
    return {"job_id": job_id, "doc_name": name, "status": "queued"}


class DirectoryRequest(BaseModel):
    path: str = RAW_DIR
    collection: str = DEFAULT_COLLECTION
    chunk_size: int = DEFAULT_CHUNK
    overlap: float = DEFAULT_OVERLAP


@app.post("/ingest/directory", status_code=202)
def ingest_directory(req: DirectoryRequest) -> dict:
    base = os.path.realpath(req.path)
    if not base.startswith("/data"):
        raise HTTPException(400, "path must be under /data")
    files = sorted(f for f in glob.glob(os.path.join(base, "**", "*"), recursive=True) if os.path.isfile(f))
    ids = [jobs.enqueue(r, f, os.path.basename(f), req.collection, req.chunk_size, req.overlap) for f in files]
    log.info("directory enqueued", extra={"path": base, "files": len(files), "collection": req.collection})
    return {"enqueued": len(ids), "job_ids": ids}


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    j = jobs.get(r, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.get("/jobs")
def recent_jobs(limit: int = 50) -> list[dict]:
    ids = r.lrange(jobs.RECENT, 0, limit - 1)
    return [{"job_id": i, **(jobs.get(r, i) or {})} for i in ids]


@app.get("/health")
def health() -> dict:
    depth = r.llen(jobs.QUEUE)
    QUEUE_DEPTH.set(depth)
    return {"status": "ok", "service": SERVICE, "queue_depth": depth}
