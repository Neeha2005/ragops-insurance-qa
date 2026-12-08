"""Generates the Grafana dashboards (dashboards as code).
Run: python infra/grafana/gen_dashboards.py"""
import json
import pathlib

OUT = pathlib.Path(__file__).parent / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
_id = 0


def panel(title, targets, x, y, w=8, h=8, kind="timeseries", unit=None, ds=PROM, **extra):
    global _id
    _id += 1
    p = {
        "id": _id, "type": kind, "title": title, "datasource": ds,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": chr(65 + i), "datasource": ds, "expr": e, "legendFormat": l} for i, (e, l) in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}} if kind == "timeseries" else {},
    }
    p.update(extra)
    return p


def row(title, y):
    global _id
    _id += 1
    return {"id": _id, "type": "row", "title": title, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "collapsed": False}


Q = 'service="gateway",endpoint="/query"'
pq = lambda q: f'histogram_quantile({q}, sum by (le) (rate(rag_http_request_duration_seconds_bucket{{{Q}}}[1m])))'
stage = lambda s, q=0.95: f'histogram_quantile({q}, sum by (le) (rate(rag_stage_duration_seconds_bucket{{stage="{s}"}}[1m])))'

panels = [
    row("Query traffic & latency (online pipeline)", 0),
    panel("Throughput (req/s)", [(f'sum(rate(rag_http_requests_total{{{Q}}}[1m]))', "queries/s"),
                                 ('sum by (service) (rate(rag_http_requests_total{endpoint=~"/embed|/retrieve|/generate"}[1m]))', "{{service}}")], 0, 1, unit="reqps"),
    panel("End-to-end latency P50 / P95 / P99", [(pq(0.5), "P50"), (pq(0.95), "P95"), (pq(0.99), "P99")], 8, 1, unit="s"),
    panel("Error rate (%)", [(f'100 * sum(rate(rag_http_requests_total{{{Q},status=~"5.."}}[1m])) / clamp_min(sum(rate(rag_http_requests_total{{{Q}}}[1m])), 1e-9)', "5xx %"),
                             ('sum by (service, kind) (rate(rag_errors_total[1m]))', "{{service}}/{{kind}}")], 16, 1, unit="percent"),
    panel("Stage latency P95", [(stage("embed"), "embedding"), (stage("qdrant_search"), "qdrant search"), (stage("rerank"), "rerank"),
                                (stage("retrieval_total"), "retrieval total"), (stage("llm"), "LLM"), (stage("end_to_end"), "end-to-end")], 0, 9, w=12, unit="s"),
    panel("Stage latency P50", [(stage("embed", 0.5), "embedding"), (stage("qdrant_search", 0.5), "qdrant search"), (stage("llm", 0.5), "LLM")], 12, 9, w=12, unit="s"),
    panel("In-flight requests per service", [('sum by (service) (rag_inflight_requests)', "{{service}}")], 0, 17, w=8),
    panel("Requests per replica (load balancing)", [('sum by (job, instance) (rate(rag_http_requests_total{endpoint=~"/query|/embed|/retrieve|/generate"}[1m]))', "{{job}} {{instance}}")], 8, 17, w=8, unit="reqps"),
    panel("Abstentions & backpressure", [('sum by (reason) (rate(rag_abstentions_total[5m]))', "abstain: {{reason}}"),
                                         ('sum(rate(rag_backpressure_rejections_total[1m]))', "rejected (503)")], 16, 17, w=8, unit="reqps"),

    row("LLM usage & cost", 25),
    panel("Tokens / s", [('sum by (type) (rate(rag_llm_tokens_total[1m]))', "{{type}}")], 0, 26, w=8),
    panel("Total tokens", [('sum by (type) (rag_llm_tokens_total)', "{{type}}")], 8, 26, w=4, kind="stat"),
    panel("Estimated LLM cost (USD)", [('sum(rag_llm_cost_usd_total)', "cost")], 12, 26, w=4, kind="stat", unit="currencyUSD", decimals=5),
    panel("LLM calls / retries", [('sum by (outcome) (rate(rag_llm_calls_total[1m]))', "{{outcome}}"), ('sum(rate(rag_llm_retries_total[1m]))', "retries")], 16, 26, w=8),

    row("Retrieval & cache", 34),
    panel("Top retrieval score (median / p10)", [('histogram_quantile(0.5, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))', "median"),
                                                 ('histogram_quantile(0.1, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))', "p10")], 0, 35, w=8),
    panel("Cache hit ratio", [('sum by (cache) (rate(rag_cache_events_total{result="hit"}[5m])) / clamp_min(sum by (cache) (rate(rag_cache_events_total[5m])), 1e-9)', "{{cache}}")], 8, 35, w=8, unit="percentunit"),
    panel("Qdrant failovers", [('sum by (node) (increase(rag_qdrant_failover_total[5m]))', "{{node}}")], 16, 35, w=8),

    row("Qdrant cluster", 43),
    panel("Vectors in collections", [('max(collections_vector_total)', "vectors")], 0, 44, w=6, kind="stat"),
    panel("Qdrant nodes up", [('sum(up{job="qdrant"})', "up")], 6, 44, w=6, kind="stat"),
    panel("Qdrant REST latency (avg)", [('sum by (instance) (rate(rest_responses_duration_seconds_sum[1m])) / clamp_min(sum by (instance) (rate(rest_responses_duration_seconds_count[1m])), 1e-9)', "{{instance}}")], 12, 44, w=12, unit="s"),
    panel("Qdrant storage (container fs usage)", [('sum by (container_label_com_docker_compose_service) (container_fs_usage_bytes{container_label_com_docker_compose_service=~"qdrant.*"})', "{{container_label_com_docker_compose_service}}")], 0, 52, w=12, unit="bytes"),
    panel("Qdrant memory", [('sum by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{container_label_com_docker_compose_service=~"qdrant.*"})', "{{container_label_com_docker_compose_service}}")], 12, 52, w=12, unit="bytes"),

    row("Offline pipeline (ingestion)", 60),
    panel("Ingestion throughput (chunks/s)", [('sum(rate(rag_ingest_chunks_total[1m]))', "chunks/s")], 0, 61, w=8),
    panel("Documents by outcome", [('sum by (status) (rag_ingest_documents_total)', "{{status}}")], 8, 61, w=8, kind="bargauge"),
    panel("Queue depth / pages parsed", [('max(rag_ingest_queue_depth)', "queue depth"), ('sum by (method) (rate(rag_ingest_pages_total[1m]))', "pages/s ({{method}})")], 16, 61, w=8),

    row("Resources (cAdvisor)", 69),
    panel("CPU per service (cores)", [('sum by (container_label_com_docker_compose_service) (rate(container_cpu_usage_seconds_total{container_label_com_docker_compose_project="ragops"}[1m]))', "{{container_label_com_docker_compose_service}}")], 0, 70, w=12),
    panel("Memory per service", [('sum by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{container_label_com_docker_compose_project="ragops"})', "{{container_label_com_docker_compose_service}}")], 12, 70, w=12, unit="bytes"),

    row("Logs (Loki)", 78),
    panel("Errors & warnings", [('{compose_service=~".+"} | json | level=~"ERROR|WARNING"', "")], 0, 79, w=24, h=9, kind="logs", ds=LOKI),
    panel("Query log (filter by request id with the variable)", [('{compose_service=~"gateway|retrieval|generation|embedding|lb"} | json | request_id=~"${request_id:regex}"', "")], 0, 88, w=24, h=10, kind="logs", ds=LOKI),
]

dash = {
    "uid": "rag-overview", "title": "RAGOps – Insurance QA Overview", "tags": ["rag", "ragops"],
    "timezone": "browser", "schemaVersion": 39, "refresh": "5s", "time": {"from": "now-30m", "to": "now"},
    "templating": {"list": [{"name": "request_id", "type": "textbox", "label": "request id", "query": ".*", "current": {"value": ".*", "text": ".*"}}]},
    "panels": panels,
}
OUT.mkdir(exist_ok=True)
(OUT / "rag-overview.json").write_text(json.dumps(dash, indent=2))
print("wrote", OUT / "rag-overview.json", len(panels), "panels")
