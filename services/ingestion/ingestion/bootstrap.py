"""One-shot bootstrap: make sure the dataset snapshot is present under
/data/raw (downloading it from the manifest if needed), then enqueue it for
indexing. Safe to re-run: duplicates are detected and skipped by workers."""
from __future__ import annotations

import json
import os
import sys
import time

import httpx

from ragcommon.logging import setup_logging

log = setup_logging("ingest-bootstrap")
RAW = os.getenv("RAW_DIR", "/data/raw")
MANIFEST = os.getenv("DATASET_MANIFEST", "/data/dataset.json")
API = os.getenv("INGESTION_API", "http://ingestion-api:8000")


def download_missing() -> None:
    manifest = json.load(open(MANIFEST))
    os.makedirs(RAW, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (ragops-dataset-fetch)"}) as c:
        for d in manifest["documents"]:
            dst = os.path.join(RAW, d["file"])
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            try:
                r = c.get(d["url"])
                r.raise_for_status()
                with open(dst, "wb") as f:
                    f.write(r.content)
                log.info("downloaded", extra={"file": d["file"], "bytes": len(r.content)})
            except Exception as e:  # noqa: BLE001
                log.error("download failed; place the file in data/raw manually", extra={"file": d["file"], "error": str(e)[:200]})


def main() -> int:
    if os.getenv("SKIP_DOWNLOAD", "false") != "true":
        download_missing()
    for _ in range(60):
        try:
            if httpx.get(f"{API}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    r = httpx.post(f"{API}/ingest/directory", json={"path": RAW}, timeout=30)
    log.info("bootstrap enqueued", extra=r.json() if r.status_code < 300 else {"status": r.status_code})
    return 0 if r.status_code < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
