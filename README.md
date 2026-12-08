# RAGOps: Scalable Insurance Policy QA

A production-style Retrieval-Augmented Generation system that answers questions about **UBL Insurers policy wordings** (motor, home, personal accident, domestic and international travel). The focus is engineering and operations: independently scalable services, a replicated vector database, monitoring, centralized logging, load testing, fault-tolerance tests and automated quality evaluation.

| Component | Technology |
|---|---|
| Vector database | Qdrant 1.15, 3-node cluster, 3 shards x replication factor 2 |
| Embedding model | `BAAI/bge-small-en-v1.5` (384-d, open source, ONNX via FastEmbed) |
| LLM | Groq API (`openai/gpt-oss-20b` by default), OpenAI-compatible |
| APIs | FastAPI microservices behind an Nginx load balancer |
| Orchestration | Docker Compose |
| Monitoring | Prometheus + Alertmanager + Grafana + cAdvisor |
| Logging | Structured JSON logs → Promtail → Grafana Loki |
| Load testing | Locust |
| Evaluation | Ragas (+ retrieval and abstention metrics) |
| Caching / queue | Redis (embedding, retrieval and answer cache; ingestion job queue) |
| OCR | Tesseract (3 of the 5 PDFs are scanned images) |

Architecture details and diagram: **[docs/architecture.md](docs/architecture.md)**. Technical report: **[docs/report.md](docs/report.md)**.

```mermaid
flowchart LR
  C((Client)) --> LB[Nginx LB :8080] --> GW[gateway xN]
  GW --> RET[retrieval xN] --> EMB[embedding xN]
  RET --> QD[(Qdrant x3)]
  GW --> GEN[generation xN] --> LLM[[Groq API]]
  IA[ingestion-api :8001] --> RQ[(Redis queue)] --> IW[ingestion-worker xN] --> EMB
  IW --> QD
  subgraph Observability
    PR[Prometheus] --> GF[Grafana :3000]
    LK[Loki] --> GF
  end
```

---

## 1. Installation and deployment

**Prerequisites:** Docker Desktop (or Docker Engine + Compose v2), about 6 GB RAM free for Docker, internet access on first build (Python packages, embedding model, PDFs), and a free Groq API key from <https://console.groq.com/keys>.

```bash
git clone https://github.com/Neeha2005/ragops-insurance-qa.git
cd ragops-insurance-qa
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
# edit .env and set GROQ_API_KEY=gsk_...
docker compose up --build -d
```

The first build downloads roughly 300 MB for the single application image (Python packages, the ~70 MB embedding model, Tesseract) plus about 500 MB of infrastructure images (Grafana, Prometheus, Qdrant, Loki, ...). On a slow connection, build with `COMPOSE_PARALLEL_LIMIT=1`. On startup the one-shot `ingest-bootstrap` container downloads the five policy PDFs listed in [`data/dataset.json`](data/dataset.json) into `data/raw/` and queues them for indexing. OCR of the scanned PDFs takes about 1–3 minutes. Progress:

```bash
curl localhost:8001/jobs                    # ingestion job status
curl localhost:6333/collections/policies    # points_count > 0 when indexed
```

If the download is blocked on your network, run `python scripts/download_dataset.py` or put the PDFs in `data/raw/` manually, then run `docker compose up -d ingest-bootstrap`.

| URL | What |
|---|---|
| <http://localhost:8080/docs> | RAG API (Swagger UI) |
| <http://localhost:8001/docs> | Ingestion API |
| <http://localhost:3000> | Grafana (dashboard “RAGOps – Insurance QA Overview”; anonymous view, admin login from `.env`) |
| <http://localhost:9090> | Prometheus (targets, alert rules) |
| <http://localhost:9093> | Alertmanager (optional: `docker compose --profile alerting up -d alertmanager`) |
| <http://localhost:6333/dashboard> | Qdrant UI |

### Live Grafana URL

```bash
docker compose --profile public up -d tunnel
docker compose logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

This opens a Cloudflare quick tunnel to Grafana, which you can share as the live monitoring URL. Grafana allows anonymous **read-only** access. Change `GRAFANA_ADMIN_PASSWORD` before you share the URL. Logs are available in the same Grafana under *Explore → Loki*.

### Scaling

```bash
docker compose up -d --scale embedding=4 --scale retrieval=4 --scale generation=4 --scale gateway=4
docker compose up -d --scale ingestion-worker=4
```

Nginx re-resolves Docker DNS every 5 s and Prometheus discovers new replicas automatically. Default replica counts are set in `.env`.

### Secrets

The Groq key is passed as a Docker **secret** (`/run/secrets/groq_api_key`), read from `GROQ_API_KEY` in `.env`. `.env` is git-ignored. Log lines are scrubbed of anything that looks like an API key or bearer token.

---

## 2. API documentation

### `POST /query` (port 8080)

```json
{ "question": "Does motor insurance cover damage caused by flooding?",
  "top_k": 5, "rerank": false, "score_threshold": null, "collection": null, "use_cache": true }
```

Response (abridged):

```json
{
  "request_id": "6c1f…",
  "answer": "Yes. Section I covers loss or damage … flood, hail, wind … [1]",
  "abstained": false,
  "sources": [{"ref": 1, "doc_name": "Motor-Insurance-Policy-Wording.pdf", "page": 1,
               "section": "Section 1 - Loss Or Damage", "score": 0.81, "snippet": "…"}],
  "contexts": ["…"],
  "timings_ms": {"embed": 9.1, "qdrant_search": 6.4, "retrieval": 21.0, "llm": 640.2, "total": 668.3},
  "usage": {"input_tokens": 1450, "output_tokens": 96}, "cost_usd": 0.00014, "model": "openai/gpt-oss-20b"
}
```

* `abstained: true` with `abstain_reason` is returned when no chunk passes the similarity threshold, or when the LLM reports `INSUFFICIENT_CONTEXT`.
* `503` with `Retry-After` is returned under backpressure, or when the LLM API is still unavailable after the bounded retries.
* `GET /health` checks the process (liveness). `GET /ready` also checks the downstream services (readiness).

### Ingestion API (port 8001)

| Method | Path | Description |
|---|---|---|
| POST | `/documents` | multipart `file` (+ optional `collection`, `chunk_size`, `overlap`) → `202 {job_id}` |
| POST | `/ingest/directory` | `{"path": "/data/raw", "collection": "policies", "chunk_size": 512, "overlap": 0.1}` |
| GET | `/jobs/{id}` | `queued / processing / indexed / duplicate / failed` + details |
| GET | `/jobs` | most recent jobs |

### Internal service APIs (through the LB)

`POST /embedding/embed {texts, kind}` · `POST /retrieval/retrieve {query, top_k, collection, rerank}` · `POST /generation/generate {question, contexts}`. In production these routes would not be published on the host.

---

## 3. Dataset and evaluation questions

**Dataset snapshot:** five policy-wording PDFs from <https://ublinsurers.com/media/policy-wordings>, snapshot of 2026-12-08, listed in [`data/dataset.json`](data/dataset.json). Motor (3 pages), Home (14 pages) and Personal Accident (3 pages) are **scanned images** and need OCR. Domestic Air Travel (19 pages) and International Air Travel (23 pages) have a text layer.

**Evaluation set:** [`eval/questions.jsonl`](eval/questions.jsonl), generated from [`eval/build_questions.py`](eval/build_questions.py). It has 50 questions with reference answers and source pages:

| Category | Count |
|---|---|
| Simple factual | 15 |
| Complex and conditional | 10 |
| Cross-document reasoning | 10 |
| Exclusions and limitations | 5 |
| Unanswerable (insurance-related, not in the documents) | 5 |
| Irrelevant (off-topic) | 5 |

All ten sample questions from the assignment are included. Each reference answer cites PDF page numbers. **Verify every reference against the PDFs before you submit**; that manual verification is part of the assignment.

---

## 4. Running evaluation, experiments, load and failure tests

All scripts run inside the `tools` container (Python 3.11 + Ragas + Locust + Docker CLI), so you don't need a local Python install:

```bash
docker compose --profile tools build tools
docker compose run --rm tools python eval/run_eval.py --name baseline
```

To run them with local Python instead (3.11 or 3.12), use `pip install -r eval/requirements.txt` and the commands below.

```bash

# Ragas + retrieval + abstention metrics for the running config
python eval/run_eval.py --name baseline

# Parameter study: chunk size (256/512/1024), overlap (0/10/20%), top-k (3/5/10), reranking
python eval/experiments.py            # indexes 5 extra collections, then evaluates 8 configs
# -> results/experiments.md, results/experiments_quality.png, results/experiments_latency.png

# Load tests: 1/2/4 replicas x 1/10/25/50/100 users
python loadtest/run_matrix.py --mode mock                               # simulated LLM (infrastructure)
python loadtest/run_matrix.py --mode real --users 1,5,10 --duration 60s # real Groq, rate limited
python loadtest/plot.py --mode mock && python loadtest/plot.py --mode real

# Reliability / fault-tolerance scenarios
python scripts/failure_tests.py       # -> results/failure_tests.md
```

* The Ragas judge uses Groq (`JUDGE_MODEL`, default `openai/gpt-oss-120b`). Free-tier rate limits make a full 8-config run slow; `--workers 1` and `EVAL_DELAY` help. You can point `JUDGE_BASE_URL` / `JUDGE_API_KEY` at another OpenAI-compatible provider.
* **Simulated vs real LLM:** `LLM_MODE=mock` replaces Groq with a simulated endpoint (300–900 ms latency, fake tokens). Use it only for infrastructure scaling tests, and report those results separately from real end-to-end numbers, as the assignment requires.

---

## 5. Monitoring, logging and alerts

**Metrics (Prometheus, `rag_*`):** request throughput, end-to-end P50/P95/P99 latency, per-stage latency (`embed`, `qdrant_search`, `rerank`, `retrieval_total`, `llm`, `end_to_end`), error rate by service and kind, in-flight requests, tokens (input/output), estimated LLM cost, LLM retries and failures, abstentions, cache hit ratio, Qdrant failovers, ingestion documents/chunks/pages (text vs OCR) and queue depth. Qdrant's own metrics give vector counts and REST latency. cAdvisor gives CPU, memory and storage per container.

**Logs:** every service writes one JSON object per line with `timestamp, level, service, request_id`, plus event fields such as `duration_ms`, `retrieved_doc_ids`, `top_score`, `usage`, `cost_usd`, `error`. Promtail ships the logs to Loki; `level` and `service` become labels and `request_id` is stored as structured metadata. To trace one request: `{compose_service=~".+"} | json | request_id="<id>"`.

**Alerts** ([`infra/prometheus/alerts.yml`](infra/prometheus/alerts.yml)): `HighQueryLatencyP95` (> 5 s), `HighErrorRate` (> 5 % 5xx), `ServiceDown`, `NoHealthyReplicas`, `LLMApiFailures`, `IngestionFailures`. They are visible in Prometheus, Alertmanager and Grafana.

---

## 6. Bonus features implemented

- Redis caching of embeddings, retrieval results and (optionally) answers
- Cross-encoder reranking (`rerank: true`, `Xenova/ms-marco-MiniLM-L-6-v2`, served by the embedding service; downloaded on first use into a shared volume, or baked in with `PRELOAD_RERANKER=1`)
- Asynchronous ingestion through a Redis work queue with competing workers
- Document versioning and incremental indexing (hash dedup, deterministic ids, old version removed after the new one is written)
- CI/CD ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): unit tests, compose validation, and a full-stack retrieval and abstention evaluation with a **quality regression gate** ([`eval/check_regression.py`](eval/check_regression.py)). It can optionally run the full Ragas evaluation with a `GROQ_API_KEY` repository secret.

## 7. Repository layout

```
common/ragcommon/        shared logging, metrics, retrying HTTP client, Qdrant failover pool
Dockerfile               ONE image for all Python services (built once, CPU-only ONNX, no torch)
requirements.txt         shared dependency set
services/embedding/      embedding + reranking service
services/retrieval/      retrieval service (+ cache)
services/generation/     LLM generation service (Groq / mock)
services/gateway/        public API, orchestration, abstention, backpressure
services/ingestion/      ingestion API, workers, parsing/OCR, chunking, bootstrap
infra/                   nginx, prometheus (+alerts), alertmanager, grafana (dashboards as code), loki, promtail
eval/                    questions, Ragas evaluation, experiments, regression gate
loadtest/                Locust workload, replica x users matrix, plots
scripts/                 dataset download, failure tests
docs/                    architecture, technical report
results/                 generated measurements (commit them for submission)
```
