"""Qdrant access with node failover.

The Qdrant cluster has 3 peers; any peer can serve reads/writes for the whole
collection (requests are forwarded internally to the shards' replicas). We
keep a client per peer and fail over to the next peer on connection errors,
so losing one node does not break retrieval or ingestion.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, TypeVar

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .metrics import QDRANT_FAILOVER

log = logging.getLogger("ragcommon.qdrant")
T = TypeVar("T")


class QdrantPool:
    def __init__(self, urls: str | None = None, timeout: int = 5) -> None:
        raw = urls or os.getenv("QDRANT_URLS", "http://qdrant1:6333")
        self.urls = [u.strip() for u in raw.split(",") if u.strip()]
        self.clients = [QdrantClient(url=u, timeout=timeout, prefer_grpc=False) for u in self.urls]
        self._primary = 0

    def call(self, fn: Callable[[QdrantClient], T]) -> T:
        last: Exception | None = None
        n = len(self.clients)
        for i in range(n):
            idx = (self._primary + i) % n
            try:
                result = fn(self.clients[idx])
                self._primary = idx
                return result
            except (ResponseHandlingException, ConnectionError, OSError) as e:
                last = e
            except UnexpectedResponse as e:
                # 5xx from a peer whose shards are unavailable -> try another peer
                if e.status_code is not None and e.status_code < 500:
                    raise
                last = e
            QDRANT_FAILOVER.labels(self.urls[idx]).inc()
            log.warning("qdrant node failed, failing over", extra={"node": self.urls[idx], "error": str(last)[:200]})
        assert last is not None
        raise last

    def ensure_collection(self, name: str, dim: int) -> None:
        shards = int(os.getenv("QDRANT_SHARDS", "3"))
        replicas = int(os.getenv("QDRANT_REPLICATION", "2"))

        def _ensure(c: QdrantClient) -> None:
            if c.collection_exists(name):
                return
            c.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                shard_number=shards,
                replication_factor=replicas,
                write_consistency_factor=1,
                on_disk_payload=True,
            )
            for field in ("doc_hash", "doc_name", "doc_id"):
                c.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)
            log.info("created collection", extra={"collection": name, "shards": shards, "replicas": replicas, "dim": dim})

        self.call(_ensure)

    def health(self) -> list[dict[str, Any]]:
        out = []
        for u, c in zip(self.urls, self.clients):
            try:
                c.get_collections()
                out.append({"node": u, "ok": True})
            except Exception as e:  # noqa: BLE001
                out.append({"node": u, "ok": False, "error": type(e).__name__})
        return out
