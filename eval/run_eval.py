"""Automated RAG evaluation.

1. Sends every question in eval/questions.jsonl to the running system
   (POST /query) and records answer, contexts, abstention, latency, tokens.
2. Retrieval metrics against the reference sources (doc-level and page-level
   hit@k and MRR) - cheap, deterministic, used as the CI regression gate.
3. Abstention metrics: correct abstention on unanswerable / irrelevant
   questions, false abstention on answerable ones.
4. Ragas metrics on answerable questions: Faithfulness, Answer Relevancy,
   Context Precision, Context Recall, Answer Correctness (LLM-as-judge via an
   OpenAI-compatible API, Groq by default).

Usage:
  python eval/run_eval.py --name baseline
  python eval/run_eval.py --name k10 --top-k 10
  python eval/run_eval.py --name c256 --collection policies_c256_o10
  python eval/run_eval.py --name smoke --no-ragas --limit 10
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))
    return s[k]


def ask(client: httpx.Client, api: str, q: dict, args) -> dict:
    payload = {"question": q["question"], "top_k": args.top_k, "rerank": args.rerank, "use_cache": False}
    if args.collection:
        payload["collection"] = args.collection
    if args.threshold is not None:
        payload["score_threshold"] = args.threshold
    for attempt in range(6):
        t = time.perf_counter()
        try:
            r = client.post(f"{api}/query", json=payload)
        except httpx.HTTPError as e:
            err = str(e)
        else:
            wall = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                d = r.json()
                d["client_latency_ms"] = wall
                return d
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 502, 503, 504):
                break
        time.sleep(min(2 ** attempt, 30))
    return {"error": err, "answer": "", "abstained": False, "sources": [], "contexts": [], "timings_ms": {}, "usage": {}}


def retrieval_metrics(rows: list[dict]) -> dict:
    doc_hits, page_hits, rr = [], [], []
    for r in rows:
        refs = r["q"]["sources"]
        if not refs:
            continue
        ref_docs = {s["doc"] for s in refs}
        ref_pages = {(s["doc"], s["page"]) for s in refs}
        got = r["resp"].get("retrieved", [])
        doc_hits.append(any(g["doc_name"] in ref_docs for g in got))
        page_hits.append(any((g["doc_name"], g.get("page")) in ref_pages for g in got))
        rank = next((i for i, g in enumerate(got, 1) if (g["doc_name"], g.get("page")) in ref_pages), None)
        rr.append(1 / rank if rank else 0.0)
    n = len(doc_hits) or 1
    return {"doc_hit_rate": sum(doc_hits) / n, "page_hit_rate": sum(page_hits) / n, "page_mrr": sum(rr) / n}


def run_ragas(rows: list[dict], judge_model: str, workers: int) -> tuple[dict, list[dict]]:
    from langchain_community.embeddings import FastEmbedEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy,
    )

    llm = LangchainLLMWrapper(ChatOpenAI(
        model=judge_model, base_url=os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1"),
        api_key=os.getenv("JUDGE_API_KEY") or os.getenv("GROQ_API_KEY"), temperature=0, max_retries=6, timeout=120,
    ))
    emb = LangchainEmbeddingsWrapper(FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5", cache_dir=os.getenv("FASTEMBED_CACHE_PATH")))
    samples = [
        {
            "user_input": r["q"]["question"],
            "response": r["resp"].get("answer", ""),
            "retrieved_contexts": r["resp"].get("contexts") or [""],
            "reference": r["q"]["reference_answer"],
        }
        for r in rows
    ]
    ds = EvaluationDataset.from_list(samples)
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall(), AnswerCorrectness()]
    res = evaluate(ds, metrics=metrics, llm=llm, embeddings=emb,
                   run_config=RunConfig(max_workers=workers, timeout=180, max_retries=10, max_wait=60), show_progress=True)
    df = res.to_pandas()
    rename = {"faithfulness": "faithfulness", "answer_relevancy": "answer_relevancy",
              "llm_context_precision_with_reference": "context_precision", "context_recall": "context_recall",
              "answer_correctness": "answer_correctness"}
    df = df.rename(columns=rename)
    cols = [c for c in rename.values() if c in df.columns]
    df["id"] = [r["q"]["id"] for r in rows]
    df["category"] = [r["q"]["category"] for r in rows]
    means = {c: float(df[c].mean()) for c in cols}
    by_cat = {cat: {c: float(g[c].mean()) for c in cols} for cat, g in df.groupby("category")}
    return {"overall": means, "by_category": by_cat}, df[["id", "category", *cols]].to_dict("records")


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--api", default=os.getenv("RAG_API", "http://localhost:8080"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    ap.add_argument("--collection", default=None)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b"))
    ap.add_argument("--workers", type=int, default=2, help="parallel Ragas judge workers (keep low for free-tier rate limits)")
    ap.add_argument("--delay", type=float, default=float(os.getenv("EVAL_DELAY", "0.5")), help="seconds between queries")
    ap.add_argument("--out", default=str(ROOT / "results" / "eval"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.questions)]
    if args.limit:
        qs = qs[: args.limit]
    out = pathlib.Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with httpx.Client(timeout=120) as c:
        # we also want the raw retrieval list (incl. chunks below threshold) for retrieval metrics
        for i, q in enumerate(qs, 1):
            resp = ask(c, args.api, q, args)
            try:
                rr = c.post(f"{args.api}/retrieval/retrieve", json={"query": q["question"], "top_k": args.top_k, "rerank": args.rerank,
                                                                     "use_cache": False, **({"collection": args.collection} if args.collection else {})})
                resp["retrieved"] = [{"doc_name": ch["doc_name"], "page": ch.get("page"), "score": ch["score"]} for ch in rr.json()["chunks"]]
            except Exception:  # noqa: BLE001
                resp["retrieved"] = []
            rows.append({"q": q, "resp": resp})
            status = "ERR" if resp.get("error") else ("ABSTAIN" if resp.get("abstained") else "ok")
            print(f"[{i:02d}/{len(qs)}] {q['category']:<12} {status:<8} {resp.get('client_latency_ms', 0):7.0f} ms  {q['question'][:60]}")
            time.sleep(args.delay)

    with open(out / "answers.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["q"]["id"], "category": r["q"]["category"], "question": r["q"]["question"],
                                "answer": r["resp"].get("answer"), "abstained": r["resp"].get("abstained"),
                                "error": r["resp"].get("error"), "sources": r["resp"].get("sources"),
                                "retrieved": r["resp"].get("retrieved"), "timings_ms": r["resp"].get("timings_ms"),
                                "usage": r["resp"].get("usage"), "client_latency_ms": r["resp"].get("client_latency_ms")}) + "\n")

    ok = [r for r in rows if not r["resp"].get("error")]
    answerable = [r for r in ok if r["q"]["answerable"]]
    neg = [r for r in ok if not r["q"]["answerable"]]
    lat = [r["resp"]["client_latency_ms"] for r in ok if "client_latency_ms" in r["resp"]]
    llm_lat = [r["resp"]["timings_ms"].get("llm") for r in ok if r["resp"]["timings_ms"].get("llm")]
    usage_in = sum(r["resp"].get("usage", {}).get("input_tokens", 0) for r in ok)
    usage_out = sum(r["resp"].get("usage", {}).get("output_tokens", 0) for r in ok)
    summary = {
        "name": args.name,
        "config": {"collection": args.collection or "default", "top_k": args.top_k, "rerank": args.rerank, "threshold": args.threshold},
        "n_questions": len(qs), "n_errors": len(rows) - len(ok),
        "latency_ms": {"avg": statistics.mean(lat) if lat else None, "p50": pct(lat, 50), "p95": pct(lat, 95), "max": max(lat) if lat else None},
        "llm_latency_ms_avg": statistics.mean(llm_lat) if llm_lat else None,
        "tokens": {"input": usage_in, "output": usage_out},
        "cost_usd": sum(r["resp"].get("cost_usd", 0) or 0 for r in ok),
        "abstention": {
            "correct_abstention_unanswerable": _rate([r for r in neg if r["q"]["category"] == "unanswerable"]),
            "correct_abstention_irrelevant": _rate([r for r in neg if r["q"]["category"] == "irrelevant"]),
            "false_abstention_answerable": _rate(answerable),
        },
        "retrieval": retrieval_metrics(answerable),
    }
    if not args.no_ragas and answerable:
        scores, per_q = run_ragas(answerable, args.judge_model, args.workers)
        summary["ragas"] = scores
        with open(out / "ragas_per_question.jsonl", "w") as f:
            for row in per_q:
                f.write(json.dumps(row) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def _rate(rows: list[dict]) -> float | None:
    return (sum(bool(r["resp"].get("abstained")) for r in rows) / len(rows)) if rows else None


if __name__ == "__main__":
    sys.exit(main())
