"""Prometheus metrics shared by every service.

Each replica exposes /metrics; Prometheus discovers replicas through Docker's
DNS (dns_sd_configs), so per-replica and aggregated views are both possible.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LAT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 20, 30)

HTTP_REQUESTS = Counter(
    "rag_http_requests_total", "HTTP requests handled", ["service", "endpoint", "method", "status"]
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds", "HTTP request latency", ["service", "endpoint"], buckets=LAT_BUCKETS
)
INFLIGHT = Gauge("rag_inflight_requests", "Requests currently being processed", ["service"])

# Per-stage latencies (the core RAGOps breakdown)
STAGE_LATENCY = Histogram(
    "rag_stage_duration_seconds",
    "Latency of individual pipeline stages",
    ["stage"],  # embed | qdrant_search | rerank | retrieval_total | llm | end_to_end
    buckets=LAT_BUCKETS,
)
ERRORS = Counter("rag_errors_total", "Errors by service and kind", ["service", "kind"])

# Embedding
EMBED_TEXTS = Counter("rag_embedded_texts_total", "Texts embedded", ["kind"])
EMBED_BATCH = Histogram("rag_embed_batch_size", "Embedding batch size", buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256))

# Retrieval
RETRIEVED_CHUNKS = Histogram("rag_retrieved_chunks", "Chunks returned per query", buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20))
TOP_SCORE = Histogram(
    "rag_retrieval_top_score", "Similarity score of the best chunk",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0),
)
CACHE = Counter("rag_cache_events_total", "Cache hits/misses", ["cache", "result"])
QDRANT_FAILOVER = Counter("rag_qdrant_failover_total", "Qdrant node failovers", ["node"])

# Generation
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens consumed", ["model", "type"])  # type=input|output
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated LLM API cost in USD", ["model"])
LLM_CALLS = Counter("rag_llm_calls_total", "LLM API calls", ["model", "outcome"])  # ok|retry|error
LLM_RETRIES = Counter("rag_llm_retries_total", "LLM API retry attempts", ["model"])

# Gateway
ABSTENTIONS = Counter("rag_abstentions_total", "Queries answered with an abstention", ["reason"])
REJECTED = Counter("rag_backpressure_rejections_total", "Requests rejected by backpressure", ["service"])

# Ingestion
INGEST_DOCS = Counter("rag_ingest_documents_total", "Documents processed by ingestion", ["status"])
INGEST_CHUNKS = Counter("rag_ingest_chunks_total", "Chunks indexed")
INGEST_PAGES = Counter("rag_ingest_pages_total", "Pages parsed", ["method"])  # text|ocr
INGEST_LATENCY = Histogram(
    "rag_ingest_document_duration_seconds", "Time to ingest one document",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300),
)
QUEUE_DEPTH = Gauge("rag_ingest_queue_depth", "Pending ingestion jobs")
