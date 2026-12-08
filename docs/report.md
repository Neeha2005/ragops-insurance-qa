# Technical Report: Scalable RAG System for Insurance Policy QA

> **How to finish this report.** Sections 1–4 and 8–9 describe the system as built. Sections 5–7 need the **measured** results from your own runs: paste in the tables and charts that the scripts generate (`results/experiments.md`, `results/load/*/summary.csv` + PNGs, `results/failure_tests.md`). Do not report numbers you did not measure.

## 1. Problem and goals

We answer natural-language questions about UBL Insurers policy wordings (coverage, exclusions, eligibility, claims) and cite the source document and page. The system must also abstain when the documents don't contain the answer. The engineering goals are independent horizontal scaling, availability during ingestion and partial failures, full observability, and measured quality.

## 2. Architecture

See [architecture.md](architecture.md) for the diagram and request flows. Summary:

* **Offline pipeline:** `ingestion-api` → Redis queue → N `ingestion-worker`s → embedding service → Qdrant.
* **Online pipeline:** Nginx → N `gateway` → N `retrieval` (→ N `embedding`, Qdrant) → N `generation` → Groq.
* **Shared state** lives only in Qdrant (vectors and metadata) and Redis (cache and queue). Every Python service is stateless and is scaled with `docker compose --scale`.
* **Observability** runs as separate containers: Prometheus, Alertmanager, Grafana, Loki, Promtail and cAdvisor.

### 2.1 Key design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Separate embedding service shared by ingestion and query | Guarantees one model and one preprocessing path for both pipelines, and scales independently of retrieval | One extra network hop (~1–5 ms) per query |
| `bge-small-en-v1.5` on ONNX (FastEmbed) | Small (~130 MB), fast on CPU, strong retrieval quality for its size, no GPU needed | 512-token input window; 1024-token chunks are truncated when embedded (see §5) |
| Token-based chunking with the model's own tokenizer | "512 tokens" really means 512 model tokens, so experiments are exact | Needs the tokenizer in the ingestion image |
| Tesseract OCR fallback per page | Motor, Home and PA wordings are scans with no text layer; without OCR they would contribute zero chunks | OCR noise (stray characters, broken tables) lowers retrieval precision on those documents; slower ingestion |
| Qdrant 3 peers, 3 shards, replication factor 2, write consistency 1 | Any single node can fail without losing data or availability; shards spread load | 2x storage; writes acknowledged by one replica can be briefly stale on the other |
| Client-side Qdrant failover across peers | Losing the peer a service talks to doesn't break it | Simple ordered failover, not latency-aware |
| Nginx with `resolve` + `least_conn` + `proxy_next_upstream` (no retry on 503) | Picks up new replicas, skips dead ones, avoids retry storms during overload or LLM outages | Nginx is a single point of failure in this Compose deployment (§8) |
| Gateway concurrency limit + 503/Retry-After | Controlled backpressure instead of unbounded queueing and timeouts | Some requests are shed under peak load |
| Two-level abstention: similarity threshold, then LLM `INSUFFICIENT_CONTEXT` | Cheap rejection of off-topic queries (no LLM cost), with the LLM as a second guard | The threshold must be tuned: too high causes false abstentions |
| Bounded retries only on transient errors (network, 429, 5xx), honouring Retry-After | Handles Groq rate limiting without amplifying load | Adds up to ~3.5 s of latency on the failure path |
| Redis queue for ingestion | Asynchronous ingestion, competing consumers and per-document locks, so the online path is never blocked | Redis is a dependency (persisted with AOF) |
| Deterministic point ids + SHA-256 dedup + versioning | Idempotent retries, no duplicates, and atomic-enough replacement of new document versions | A changed file creates new ids; old ones are deleted afterwards |

## 3. Data processing

* **Parsing:** PyMuPDF text layer first; a page with fewer than 80 characters is rendered at 300 dpi and OCR'd with Tesseract.
* **Cleaning:** removes the PDF-editor watermark that appears on every page of one document, re-joins hyphenated words, collapses whitespace and drops OCR garbage lines.
* **Metadata:** `doc_id`, `doc_name`, `doc_hash`, `page`, `section` (heading detection: upper-case headings, *Section/Exclusions/Benefits/Conditions/What it covers* patterns), `chunk_index`, `n_tokens`, chunk parameters, `version`, `ocr` flag.
* **Duplicate prevention:** a document whose SHA-256 is already in the collection is skipped. A Redis lock stops two workers from indexing the same file at once.
* **Failure handling:** unsupported, corrupt and empty files raise `InvalidDocument`; the job is marked `failed`, a structured error is logged, the `IngestionFailures` alert fires, and the worker continues.

## 4. Evaluation methodology

* **Dataset:** 50 questions ([eval/questions.jsonl](../eval/questions.jsonl)): 15 simple, 10 complex/conditional, 10 cross-document, 5 exclusions, 5 unanswerable and 5 irrelevant. Each has a reference answer and source pages, checked by hand against the PDFs.
* **Ragas metrics** on the 40 answerable questions, with an LLM judge (Groq `llama-3.3-70b-versatile`) and bge-small embeddings: Faithfulness, Answer Relevancy, Context Precision (with reference), Context Recall and Answer Correctness.
* **Retrieval metrics**, deterministic and free: document hit@k, page hit@k and page MRR against the reference sources.
* **Abstention**, evaluated separately: correct-abstention rate on unanswerable and on irrelevant questions, and false-abstention rate on answerable questions.
* **Latency** is measured client-side (wall clock) and server-side (per-stage timings in the response and Prometheus histograms).
* **Experiments:** one factor at a time around the baseline (chunk 512, overlap 10 %, k 5, no rerank): chunk size 256/512/1024, overlap 0/10/20 %, top-k 3/5/10, and reranking on/off. That is 8 configurations, each chunking variant in its own collection.

## 5. Experimental results

*Paste `results/experiments.md` here and embed `results/experiments_quality.png` and `results/experiments_latency.png`.*

Points to discuss once the numbers are in:

* **Chunk size.** Small chunks (256) tend to raise context precision but lower recall for conditional and cross-document questions. Large chunks (1024) do the opposite, use more prompt tokens and cost more, and are **truncated to 512 tokens by the embedding model**, so their vectors only represent the first half.
* **Overlap.** It mainly helps when clauses span chunk boundaries (lists of exclusions, depreciation tables), at the cost of more chunks and storage.
* **Top-k.** Higher k usually raises recall and correctness on cross-document questions, but adds input tokens and LLM latency and can lower faithfulness and precision because of distracting context.
* **Reranking** should raise precision at the same k, at the cost of extra CPU latency per query in the retrieval service.
* **Quality vs cost:** compare input tokens and cost per configuration (Groq list price for llama-3.1-8b-instant was used for estimates).
* **Abstention:** report correct-abstention on unanswerable and irrelevant questions, false-abstention on answerable ones, and how the threshold (0.55) was chosen.

## 6. Load testing and scalability

*Paste the `results/load/mock/summary.csv` table, `load_comparison.png` and `cpu_by_service.png`. Report the real-LLM results (`results/load/real/`) separately.*

Workloads: 1, 10, 25, 50 and 100 concurrent users × 1, 2 and 4 replicas of gateway, retrieval, embedding and generation (60 s per run, 0.5–1.5 s think time, cache disabled).

Points to discuss:

* Throughput, average and P95 latency, and error rate per replica count.
* Where the bottleneck is. With the simulated LLM it's usually the CPU-bound **embedding** service, then Qdrant. With the real LLM it's the **external rate limit**: 429s appear and retries add latency.
* What horizontal scaling improved, and where it stopped helping (shared host CPU, the single Nginx instance, Qdrant).
* **Groq rate limits:** record the limits shown for your account at <https://console.groq.com/settings/limits> for `llama-3.1-8b-instant` and the judge model (requests/min, tokens/min, requests/day), and how the system behaved when it hit them.

| Model | RPM | TPM | RPD | Observed behaviour |
|---|---|---|---|---|
| llama-3.1-8b-instant | | | | |
| llama-3.3-70b-versatile (judge) | | | | |

## 7. Reliability and fault tolerance

*Paste `results/failure_tests.md`.* `scripts/failure_tests.py` automates the seven scenarios:

| Scenario | Mechanism |
|---|---|
| Embedding replica fails | Nginx `max_fails` + `proxy_next_upstream`; client retries with jitter |
| Qdrant node fails | Replication factor 2 + client failover across peers |
| LLM API unavailable | 3 bounded attempts with backoff → 503 `llm_unavailable` + Retry-After; alert `LLMApiFailures` |
| Invalid document | `InvalidDocument` → job `failed`, worker continues |
| Duplicate document | SHA-256 check in Qdrant + Redis lock → job `duplicate` |
| High concurrent load | Gateway semaphore → 503 + Retry-After; least_conn balancing |
| Relevant context unavailable | Similarity threshold + LLM `INSUFFICIENT_CONTEXT` → abstention |

## 8. Limitations

* Everything runs on one Docker host, so "horizontal" replicas share the same CPUs. Gains flatten once the host saturates.
* Nginx and Redis are single instances, and therefore single points of failure. In production they would be replaced by a managed load balancer and Redis Sentinel or a managed cache.
* OCR quality on scanned PDFs: tables (such as motor depreciation) and stamps are partly garbled.
* The LLM judge is itself an LLM. Ragas scores have variance and inherit the judge's biases; the 8B generator and 70B judge come from the same model family.
* Free-tier Groq rate limits cap real end-to-end throughput far below what the infrastructure can serve.
* 1024-token chunks exceed the embedding model's 512-token window.
* The similarity-threshold abstention is global, not calibrated per query type.

## 9. Improvements / future work

* Hybrid dense + sparse (BM25/SPLADE) retrieval for exact terms such as amounts and clause numbers.
* A layout-aware parser or a better OCR model for scanned tables; section-aware chunking.
* Semantic answer cache (embedding similarity) instead of exact-match caching.
* Kubernetes with HPA on CPU and in-flight requests, and a replicated Redis.
* OpenTelemetry tracing with Tempo, linked from Loki logs by request id.
* A per-category abstention threshold learned from the evaluation set; a guard model for off-topic queries.
* Streaming responses to cut time-to-first-token.
