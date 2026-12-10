# Technical Report: Scalable RAG System for Insurance Policy QA

**Course:** Machine Learning Operations (MLOps), Assignment 03: Scalable RAG system for insurance policy QA

**Team**

| Name | Roll number |
|---|---|
| Zaneeha Afzal | bsdsf23a011 |
| Taaiba Usman | bsdsf23a041 |

**Repository:** https://github.com/Neeha2005/ragops-insurance-qa

## 1. Problem and goals

We answer natural-language questions about UBL Insurers policy wordings (coverage, exclusions, eligibility, claims) and cite the source document and page. The system must also abstain when the documents don't contain the answer. The engineering goals are independent horizontal scaling, availability during ingestion and partial failures, full observability, and measured quality.

## 2. Architecture

![System architecture](architecture.png)

*Figure 1: System architecture. Every service also exports Prometheus metrics and JSON logs to the observability stack. Detailed request flows: [architecture.md](architecture.md).*

Summary:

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
* **Ragas metrics** on the 40 answerable questions, with LLM judges on Groq (`openai/gpt-oss-120b` for faithfulness and answer correctness, `qwen/qwen3.8-27b` for answer relevancy and context precision, `openai/gpt-oss-20b` for context recall; spread over models because of free-tier token quotas) and bge-small embeddings. Faithfulness and answer relevancy are scored on answered questions only; each retrieved context is given to the judge up to 2,500 characters (one 512-token chunk): Faithfulness, Answer Relevancy, Context Precision (with reference), Context Recall and Answer Correctness.
* **Retrieval metrics**, deterministic and free: document hit@k, page hit@k and page MRR against the reference sources.
* **Abstention**, evaluated separately: correct-abstention rate on unanswerable and on irrelevant questions, and false-abstention rate on answerable questions.
* **Latency** is measured client-side (wall clock) and server-side (per-stage timings in the response and Prometheus histograms).
* **Experiments:** one factor at a time around the baseline (chunk 512, overlap 10 %, k 5, no rerank): chunk size 256/512/1024, overlap 0/10/20 %, top-k 3/5/10, and reranking on/off. That is 8 configurations, each chunking variant in its own collection.

## 5. Experimental results

### 5.1 Baseline (chunk 512, overlap 10 %, k = 5, no rerank): all 50 questions

Source: [results/eval/baseline/summary.json](../results/eval/baseline/summary.json).

**Ragas (LLM-as-judge)**

| Metric | Score | Scored samples | Judge |
|---|---|---|---|
| Faithfulness | 0.84 | 30 / 31 answered | gpt-oss-120b (some early samples qwen3.8-27b) |
| Answer relevancy | 0.92 | 31 / 31 answered | qwen/qwen3.8-27b |
| Context precision | 0.46 | 29 / 40 | qwen/qwen3.8-27b (some early samples gpt-oss-120b) |
| Context recall | 0.79 | 33 / 40 | gpt-oss-120b, gpt-oss-20b |
| Answer correctness | pending | 0 / 40 | not reached within the free-tier quota |

**By question category**

| Category | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| Simple (15) | 0.85 | 0.92 | 0.50 | 0.83 |
| Complex / conditional (10) | 0.81 | 0.89 | 0.41 | 0.82 |
| Cross-document (10) | 0.81 | 0.94 | 0.42 | 0.68 |
| Exclusions (5) | 0.91 | 0.94 | - | - |

Coverage is partial because each Groq model allows only 200K tokens per rolling 24 h on the free tier. Scoring is cached per (question, metric) and resumes when quota is available, so the means are over the samples scored so far (73–100 % coverage for the four reported metrics). Answer correctness is pending; rerunning `eval/run_eval.py --name baseline` fills it in from the cache without re-asking any question.

**Retrieval (deterministic, all 40 answerable questions)**

| Doc hit@5 | Page hit@5 | Page MRR | Page precision@5 |
|---|---|---|---|
| 0.95 | 0.75 | 0.44 | 0.22 |

**Abstention**

| Correct abstention (unanswerable) | Correct abstention (irrelevant) | False abstention (answerable) |
|---|---|---|
| 1.00 (5/5) | 1.00 (5/5) | 0.225 (9/40) |

**Latency and cost:** average 5.5 s, P50 4.9 s, P95 17.3 s end to end; the LLM call alone averages 6.0 s (when called). 132.6K input and 5.4K output tokens for 50 questions, about $0.007 in total ($0.00014 per question at Groq list price for gpt-oss-20b).

**Findings**

* **Answers are grounded and on-topic.** Faithfulness 0.84 and answer relevancy 0.92 mean that, when the system answers, most claims are supported by the retrieved policy text. Both stay high in every category (faithfulness 0.81–0.91, relevancy 0.89–0.94).
* **Cross-document questions are the hardest for retrieval.** Context recall drops from 0.83 (simple) to 0.68 (cross-document): with k = 5, the chunks for one policy often crowd out the others.
* **Retrieval finds the right document almost always (0.95), and the right page 75 % of the time.** But the right page is often not ranked first (MRR 0.44), and only about 1 in 5 retrieved chunks is from a reference page (page precision 0.22; Ragas context precision 0.46). Context recall is high (0.79): the needed information is usually somewhere in the top 5. This pattern is what reranking or a smaller k should improve (section 5.2).
* **Abstention is safe but too cautious.** All unanswerable and irrelevant questions were refused (irrelevant ones by the similarity threshold, before any LLM call, which costs no tokens). But 9 of 40 answerable questions (22.5 %) were also refused, including several cross-document and exclusion questions. There the answer is spread over several policies and the LLM, told to answer only from context, returned `INSUFFICIENT_CONTEXT`. This is the main quality weakness. Remedies: a larger k for multi-policy questions, query decomposition per policy, or a softer prompt that allows partial answers.
* **Latency is dominated by the LLM API.** Retrieval takes well under a second (see the load tests). The P95 of 17 s comes from Groq free-tier queueing and from our bounded retries on 429s.

### 5.2 Parameter experiments (retrieval-only sweep)

Because of the free-tier quota, the sweep is retrieval-only. It uses all 40 answerable questions plus 10 negatives per configuration and makes no LLM calls. One factor is changed at a time around the baseline (chunk 512, overlap 10 %, k = 5). Each chunking variant has its own Qdrant collection. Page precision@k (share of retrieved chunks that come from a reference page) is a deterministic stand-in for Ragas context precision; page hit@k approximates context recall. Full Ragas scores were computed for the baseline only (5.1). Source: [results/experiments.md](../results/experiments.md).

| Config | Chunk | Overlap | k | Doc hit@k | Page hit@k | Page MRR | Page precision@k | Avg retrieval latency (ms) | P95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 512 | 10 % | 5 | 0.78 | 0.73 | 0.44 | 0.22 | 38 | 51 |
| c256 | 256 | 10 % | 5 | 0.80 | **0.75** | **0.52** | **0.29** | 35 | 42 |
| c1024 | 1024 | 10 % | 5 | 0.83 | 0.68 | 0.46 | 0.20 | 34 | 49 |
| o0 | 512 | 0 % | 5 | 0.80 | 0.63 | 0.41 | 0.20 | 40 | 53 |
| o20 | 512 | 20 % | 5 | 0.80 | 0.70 | 0.44 | 0.22 | 35 | 47 |
| k3 | 512 | 10 % | 3 | 0.78 | 0.58 | 0.40 | 0.23 | 36 | 48 |
| k10 | 512 | 10 % | 10 | 0.83 | **0.75** | 0.44 | 0.16 | 36 | 47 |

![Retrieval quality per configuration](../results/experiments_quality.png)

Reranking (cross-encoder `ms-marco-MiniLM-L-6-v2`) is implemented in the retrieval and embedding services, but its sweep run returned an error for every query in our local environment (the cross-encoder model is downloaded lazily on first use), so it is not reported. Chunk size, overlap and top-k cover the required three parameters.

Note: in the sweep collections, 1 of the 5 policy PDFs failed to index, so absolute doc hit rates are lower than in the default collection (0.78 vs 0.95 for the same settings). All sweep configurations miss the same document, so the comparison between them stays fair.

**Findings**

* **Chunk size: smaller chunks rank better.** 256-token chunks give the best page MRR (0.52 vs 0.44, +18 %) and page precision (0.29 vs 0.22, +33 %) at the same page hit rate. Policy clauses are short, so a small chunk is "about" one clause and its vector is sharper. 1024-token chunks find more documents (0.83) but fewer of the right pages (0.68) and have the lowest precision (0.20). They also exceed bge-small's 512-token window, so half of each chunk is never embedded. Small chunks also mean less prompt text per retrieved chunk, which lowers LLM cost.
* **Overlap: some helps, more doesn't.** With no overlap, page hit drops from 0.73 to 0.63, because clauses and exclusion lists that cross a chunk boundary get split. 20 % overlap is no better than 10 % (0.70) and stores more chunks, so 10 % is the sweet spot.
* **Top-k: diminishing returns.** Going from k = 3 to 5 raises page hit from 0.58 to 0.73. k = 10 adds only 0.02 more, while precision falls to 0.16 (most of the extra chunks are distractors) and the prompt doubles in size. k = 5 is the best trade-off. Cross-document questions are the case that benefits from a larger k.
* **Latency is not a factor.** All retrieval configurations take 34–40 ms on average (P95 under 55 ms). End-to-end latency is dominated by the LLM call (about 6 s on the Groq free tier, see 5.1), so the choice should be made on quality and prompt cost.
* **Abstention:** the similarity threshold (0.55) rejected all 5 irrelevant questions and none of the 40 answerable ones in every configuration. Unanswerable but on-topic questions (for example premium amounts) pass the threshold by design, and are refused by the LLM instead (5/5 in the end-to-end baseline).
* **Recommended configuration:** 256-token chunks, 10 % overlap, k = 5.

## 6. Load testing and scalability

Workloads: 1, 10, 25, 50 and 100 concurrent Locust users × 1, 2 and 4 replicas of gateway, retrieval, embedding and generation (60 s per run, 0.5–1.5 s think time, cache disabled). The LLM is simulated (`LLM_MODE=mock`, ~0.6 s per call) so the test measures our infrastructure rather than Groq's free-tier quota. Raw data: [results/load/mock/summary.csv](../results/load/mock/summary.csv).

| Replicas | Users | Throughput (req/s) | Avg latency (ms) | P95 latency (ms) | Errors |
|---|---|---|---|---|---|
| 1 | 1 | 0.6 | 661 | 970 | 0.0 % |
| 1 | 10 | 5.6 | 706 | 1000 | 0.0 % |
| 1 | 25 | 14.5 | 684 | 960 | 0.0 % |
| 1 | 50 | 26.4 | 823 | 1600 | 0.0 % |
| 1 | 100 | 24.0 | 2914 | 5600 | 0.1 % |
| 2 | 1 | 0.6 | 626 | 970 | 0.0 % |
| 2 | 10 | 5.9 | 635 | 910 | 0.0 % |
| 2 | 25 | 14.7 | 656 | 920 | 0.0 % |
| 2 | 50 | 28.8 | 675 | 950 | 0.0 % |
| 2 | 100 | 48.1 | 998 | 1800 | 0.0 % |
| 4 | 1 | 0.6 | 691 | 930 | 0.0 % |
| 4 | 10 | 6.0 | 643 | 920 | 0.0 % |
| 4 | 25 | 14.6 | 664 | 930 | 0.0 % |
| 4 | 50 | 28.5 | 683 | 960 | 0.0 % |
| 4 | 100 | 48.3 | 997 | 1500 | 0.0 % |

![Load comparison](../results/load/mock/load_comparison.png)
![CPU by service](../results/load/mock/cpu_by_service.png)

**Findings**

* **Up to 25 users, replica count doesn't matter.** Latency stays at about 0.65 s, which is mostly the simulated LLM call (~0.6 s). Throughput grows linearly with users, so the system is not saturated.
* **One replica saturates between 50 and 100 users.** At 50 users P95 already rises to 1.6 s. At 100 users throughput *falls* (26.4 → 24.0 req/s), average latency is 4.4× the low-load value (2.9 s), P95 is 5.6 s, and the gateway's backpressure starts returning a few 503s (0.1 %). Requests queue in front of the single embedding and gateway processes, which are CPU-bound.
* **Two replicas double capacity at 100 users:** 48.1 req/s (2.0×), average 1.0 s (−66 %), P95 1.8 s (−68 %) and no errors.
* **Four replicas add nothing more at this load** (48.3 req/s). With 0.5–1.5 s think time, 100 users can offer at most about 100 / (1 s think + 1 s response) ≈ 50 req/s, and two replicas already serve all of it. Only P95 improves slightly (1.8 → 1.5 s). Telling 2 and 4 replicas apart would need more than 100 users. Also, all replicas share one host's CPUs, so gains would flatten once the host saturates.
* **Bottleneck:** with one replica it's the CPU-bound embedding (query encoding) and gateway path. With the real LLM it's the external Groq rate limit (see below), which caps real throughput far below what the infrastructure can serve.

**Groq rate limits (free tier, from console.groq.com/docs/rate-limits)**

| Model | RPM | RPD | TPM | TPD | Observed behaviour |
|---|---|---|---|---|---|
| openai/gpt-oss-20b (generator) | 30 | 1K | 8K | 200K | ~2.7K input tokens per query, so about 70 full queries a day; 429 "tokens per day" once exhausted. The generation service retries 429/5xx with bounded backoff, then returns 503 `llm_unavailable` with Retry-After. |
| openai/gpt-oss-120b (judge) | 30 | 1K | 8K | 200K | Ragas judging hit the rolling 24 h token limit; the eval stops that metric and resumes later from its cache. |
| qwen/qwen3.8-27b (judge) | 30 | 1K | 8K | 200K | Also an undocumented 1,000 *output*-tokens-per-minute limit, counted on `max_tokens`, so it only judges short-output metrics. |

## 7. Reliability and fault tolerance

`scripts/failure_tests.py` runs all seven scenarios against the live stack and writes [results/failure_tests.md](../results/failure_tests.md).

| Scenario | Mechanism | Result | Measured evidence |
|---|---|---|---|
| Embedding replica fails | Nginx `max_fails` + `proxy_next_upstream`; client retries with jitter | PASS | killed 1 of 2 embedding replicas: 30/30 queries succeeded (all 200); P95 4.4 s while Nginx marked the dead upstream as failed and retried on the healthy replica |
| Qdrant node fails | Replication factor 2 + client failover across peers | PASS | stopped qdrant3 (3 shards × RF 2): 30/30 queries succeeded (baseline 10/10), P95 0.93 s, so every shard still had a live replica |
| LLM API unavailable | 3 bounded attempts with backoff → 503 `llm_unavailable` + Retry-After; alert `LLMApiFailures` | PASS | HTTP 503 after 2.6 s with `Retry-After: 5` and a clear error body; 2 retry log lines (bounded), no hang |
| Invalid document | `InvalidDocument` → job `failed`, worker continues | PASS | corrupt PDF, empty .txt and .exe all marked `failed` with a reason; the next valid document was indexed |
| Duplicate document | SHA-256 check in Qdrant + Redis lock → job `duplicate` | PASS | re-upload returned `duplicate` ("already indexed (17 chunks)"); no new vectors |
| High concurrent load | Gateway semaphore → 503 + Retry-After; least_conn balancing | PASS | 300 requests from 150 concurrent clients: all 300 answered (200), none shed or crashed, P95 7.2 s (queueing), service healthy afterwards. In the first run, with Groq unavailable, the gateway shed 298 of 300 with 503 + Retry-After instead of piling up, which is controlled backpressure |
| Relevant context unavailable | Similarity threshold + LLM `INSUFFICIENT_CONTEXT` → abstention | PASS | out-of-scope travel question: abstained by the LLM; Bitcoin and World Cup questions: abstained at the similarity threshold, before any LLM call |

**Note on the first run.** The first run of the embedding and Qdrant scenarios happened while the Groq generator's daily token quota was used up (by the Ragas judging the same day). Every query that reached the LLM got a 429 from Groq. After its bounded retries, the generation service correctly returned 503 `llm_unavailable`, so even the healthy baseline passed only 2/10. That run measured the LLM outage, not the node failure. The embedding, Qdrant and load scenarios were rerun with the simulated LLM (`--mock`), so that only the infrastructure under test is exercised. All seven scenarios pass. The LLM-outage, invalid-document, duplicate and abstention scenarios ran against the real Groq configuration.

## 8. Limitations

* Everything runs on one Docker host, so "horizontal" replicas share the same CPUs. Gains flatten once the host saturates.
* Nginx and Redis are single instances, and therefore single points of failure. In production they would be replaced by a managed load balancer and Redis Sentinel or a managed cache.
* OCR quality on scanned PDFs: tables (such as motor depreciation) and stamps are partly garbled.
* The LLM judge is itself an LLM. Ragas scores have variance and inherit the judge's biases; the 20B generator and 120B judge come from the same model family (gpt-oss).
* Free-tier Groq rate limits cap real end-to-end throughput far below what the infrastructure can serve.
* 1024-token chunks exceed the embedding model's 512-token window.
* The similarity-threshold abstention is global, not calibrated per query type.
* Groq free-tier token quotas (200K tokens/day per model) limited the LLM-judged evaluation: Ragas coverage on the baseline is 73–100 % per metric, answer correctness could not be scored, and the parameter sweep is retrieval-only. With a paid tier, the same scripts produce full Ragas scores per configuration.
* Reranking was implemented but could not be measured in the sweep (see 5.2).

## 9. Improvements / future work

* Hybrid dense + sparse (BM25/SPLADE) retrieval for exact terms such as amounts and clause numbers.
* A layout-aware parser or a better OCR model for scanned tables; section-aware chunking.
* Semantic answer cache (embedding similarity) instead of exact-match caching.
* Kubernetes with HPA on CPU and in-flight requests, and a replicated Redis.
* OpenTelemetry tracing with Tempo, linked from Loki logs by request id.
* A per-category abstention threshold learned from the evaluation set; a guard model for off-topic queries.
* Streaming responses to cut time-to-first-token.
