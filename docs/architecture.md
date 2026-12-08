# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline pipeline – ingestion"]
    SRC[(Policy PDFs<br/>data/raw + uploads)] --> IAPI[ingestion-api<br/>FastAPI :8001]
    IAPI -- enqueue job --> Q[(Redis queue)]
    Q --> W1[ingestion-worker 1<br/>parse / OCR, chunk,<br/>dedup, versioning]
    Q --> W2[ingestion-worker N]
  end

  subgraph Online["Online pipeline – query processing"]
    U((Client)) --> LB[Nginx load balancer :8080<br/>least_conn, DNS re-resolve,<br/>next_upstream on failure]
    LB --> GW[gateway x N<br/>backpressure, abstention,<br/>answer cache]
    GW --> LB
    LB --> RET[retrieval x N<br/>query embedding cache,<br/>optional rerank step]
    LB --> GEN[generation x N<br/>prompt + citations,<br/>bounded retries, cost]
    GEN -- HTTPS --> LLM[[Groq LLM API<br/>or simulated endpoint]]
  end

  W1 & W2 -- /embedding --> LB
  RET -- /embedding --> LB
  LB --> EMB[embedding x N<br/>bge-small-en-v1.5 ONNX<br/>+ cross-encoder rerank]

  subgraph Qdrant["Qdrant cluster (3 shards x replication 2)"]
    Q1[(qdrant1)] --- Q2[(qdrant2)] --- Q3[(qdrant3)]
  end
  W1 & W2 -- upsert --> Qdrant
  RET -- search, node failover --> Qdrant
  RET & GW -. cache .-> R[(Redis)]

  subgraph Obs["Observability (independent deployment)"]
    P[Prometheus + alert rules] --> AM[Alertmanager]
    P --> G[Grafana dashboards]
    L[Loki] --> G
    PT[Promtail] --> L
    CA[cAdvisor] --> P
  end
  GW & RET & GEN & EMB & IAPI & W1 & Qdrant -. /metrics .-> P
  GW & RET & GEN & EMB & W1 & LB -. JSON logs .-> PT
```

## Request flow (online)

1. `POST /query` hits Nginx, which picks the least-loaded **gateway** replica and attaches an `X-Request-ID`.
2. The gateway acquires a concurrency slot (`MAX_INFLIGHT`); if none frees within 2 s it returns **503 + Retry-After** (backpressure).
3. Gateway → `/retrieval/retrieve` (through Nginx). Retrieval embeds the query via `/embedding/embed` (Redis-cached), searches Qdrant (fails over across the 3 peers) and optionally reranks the candidates with a cross-encoder hosted in the embedding service (falls back to dense order if reranking fails).
4. Chunks below the similarity threshold (`ABSTAIN_SCORE_THRESHOLD`, default 0.55) are discarded. If nothing is left, the gateway **abstains** without calling the LLM.
5. Otherwise gateway → `/generation/generate`. Generation builds a numbered-context prompt that requires `[n]` citations and the literal `INSUFFICIENT_CONTEXT` when the context is not enough; it calls Groq with bounded retries (3 attempts, exponential backoff, honours `Retry-After`).
6. The response carries the answer, cited sources (document, page, section, score), per-stage timings, token usage and estimated cost.

The request id travels through every hop and appears in every JSON log line, so one Loki query (`| json | request_id="..."`) shows the whole request across services.

## Offline flow

`ingestion-api` stores the file and pushes a job on a Redis list; any number of `ingestion-worker` replicas `BLPOP` jobs. A worker hashes the file (SHA-256), takes a Redis lock, skips it if the hash is already in the collection (**duplicate prevention**), parses it with PyMuPDF and falls back to **Tesseract OCR** for image-only pages (Motor, Home and Personal Accident PDFs are scans), cleans the text, detects section headings, chunks by **model tokens** with overlap, embeds in batches of 32 and upserts into Qdrant with deterministic point ids (`uuid5(hash, chunk params, index)`) so retries are idempotent. If a document with the same name but a different hash already exists, the old version's points are deleted **after** the new ones are written (**versioning without downtime**). Invalid files are recorded as failed jobs and logged; the worker carries on.

Because ingestion only talks to the embedding service and Qdrant, and the online services are separate containers, indexing never blocks query serving (the experiments index 5 extra collections while the system keeps answering).

## Scaling strategy

| Service | How it scales | Notes |
|---|---|---|
| ingestion-worker | `--scale ingestion-worker=N` | Competing consumers on a Redis queue; per-document locks |
| embedding | `--scale embedding=N` | Stateless, CPU-bound; model baked into image |
| retrieval | `--scale retrieval=N` | Stateless; Redis cache shared by replicas |
| generation | `--scale generation=N` | Stateless; I/O-bound, limited by LLM rate limits |
| gateway | `--scale gateway=N` | Stateless; Nginx least_conn balancing |
| Qdrant | 3 peers, `shard_number=3`, `replication_factor=2` | Survives loss of any single node |
| monitoring | separate containers | Prometheus discovers replicas through Docker DNS |
| evaluation | `--workers N` | Ragas judge calls run in parallel |
