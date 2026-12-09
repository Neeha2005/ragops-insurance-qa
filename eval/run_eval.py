"""Automated RAG evaluation (free-tier friendly, resumable).

1. Sends each question in eval/questions.jsonl to the running system
   (POST /query) and stores answer, contexts, abstention, latency, tokens.
   Answers are saved per question and reused on reruns (resume).
2. Retrieval metrics against the reference sources (doc/page hit@k, page MRR,
   page-level precision@k) - deterministic, no LLM, used as CI gate.
3. Abstention: correct abstention on unanswerable / irrelevant questions,
   false abstention on answerable ones.
4. Ragas (LLM-as-judge) on answerable questions: faithfulness,
   answer_relevancy, context_precision, context_recall, answer_correctness.
   - each metric runs as its own pass, on its own judge model (spread over
     JUDGE_MODELS so each model's daily token quota is used separately)
   - judge contexts are trimmed (--judge-context-chars) and Ragas few-shot
     examples are cut to one per prompt, to save tokens
   - judging runs in small batches; before each batch the judge is probed and
     the metric is skipped as soon as the judge's daily quota is used up
   - every finished (question, metric) score is cached; a rerun only scores
     what is missing (e.g. the next day after hitting a daily limit)
   - faithfulness / answer_relevancy are scored on answered questions only
     (an abstention has no claims to check); abstention is reported separately

Usage:
  python eval/run_eval.py --name baseline
  python eval/run_eval.py --name k10 --top-k 10 --sample 20 --metrics faithfulness,answer_relevancy,context_recall,answer_correctness
  python eval/run_eval.py --name smoke --no-ragas --limit 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import statistics
import sys
import time
from collections import defaultdict

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALL_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
# relative judge token cost per sample -> used to balance metrics over judge models
WEIGHT = {"context_precision": 6, "faithfulness": 4, "context_recall": 3, "answer_correctness": 2, "answer_relevancy": 1}
ANSWERED_ONLY = {"faithfulness", "answer_relevancy"}  # meaningless on an abstention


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
    return s[max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))]


def select_questions(qs: list[dict], sample: int | None, limit: int | None) -> list[dict]:
    if limit:
        return qs[:limit]
    if not sample:
        return qs
    # deterministic stratified sample: round-robin over answerable categories
    by_cat = defaultdict(list)
    for q in qs:
        if q["answerable"]:
            by_cat[q["category"]].append(q)
    picked, i = [], 0
    while len(picked) < sample and any(by_cat.values()):
        cat = sorted(by_cat)[i % len(by_cat)]
        if by_cat[cat]:
            picked.append(by_cat[cat].pop(0))
        i += 1
    neg = [q for q in qs if q["category"] == "unanswerable"][:2] + [q for q in qs if q["category"] == "irrelevant"][:2]
    return picked + neg


def retrieve_only(client: httpx.Client, api: str, q: dict, args) -> dict:
    """No LLM: retrieval + the gateway's first-stage (similarity threshold) abstention."""
    payload = {"query": q["question"], "top_k": args.top_k, "rerank": args.rerank, "use_cache": False}
    if args.collection:
        payload["collection"] = args.collection
    thr = args.threshold if args.threshold is not None else float(os.getenv("ABSTAIN_SCORE_THRESHOLD", "0.55"))
    err = ""
    for attempt in range(4):
        t = time.perf_counter()
        try:
            r = client.post(f"{api}/retrieval/retrieve", json=payload)
        except httpx.HTTPError as e:
            err = str(e)
        else:
            wall = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                chunks = r.json()["chunks"]
                top = max((c["score"] for c in chunks), default=0.0)
                return {"answer": "", "abstained": top < thr, "contexts": [c["text"] for c in chunks],
                        "retrieved": [{"doc_name": c["doc_name"], "page": c.get("page"), "score": c["score"]} for c in chunks],
                        "client_latency_ms": wall, "timings_ms": {}, "usage": {}, "top_score": top}
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 502, 503, 504):
                break
        time.sleep(min(2 ** attempt, 10))
    return {"error": err, "answer": "", "abstained": False, "contexts": [], "retrieved": [], "timings_ms": {}, "usage": {}}


def ask(client: httpx.Client, api: str, q: dict, args) -> dict:
    payload = {"question": q["question"], "top_k": args.top_k, "rerank": args.rerank, "use_cache": False}
    if args.collection:
        payload["collection"] = args.collection
    if args.threshold is not None:
        payload["score_threshold"] = args.threshold
    err = ""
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
    doc_hits, page_hits, rr, prec = [], [], [], []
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
        prec.append(sum((g["doc_name"], g.get("page")) in ref_pages for g in got) / len(got) if got else 0.0)
    n = len(doc_hits) or 1
    return {"doc_hit_rate": sum(doc_hits) / n, "page_hit_rate": sum(page_hits) / n, "page_mrr": sum(rr) / n,
            "page_precision_at_k": sum(prec) / n}


# ----------------------------------------------------------------- Ragas
def _judge_family(model: str) -> dict:
    """Per-model request settings. qwen on the Groq free tier allows only 1000 output
    tokens per minute (counted on max_tokens), so max_tokens is kept small and calls run one at a time."""
    if "gpt-oss" in model:
        return {"extra": {"reasoning_effort": "low", "include_reasoning": False}, "max_tokens": 2048, "workers": None}
    if "qwen" in model:
        return {"extra": {"reasoning_effort": "none", "reasoning_format": "hidden"}, "max_tokens": 450, "workers": 1}
    return {"extra": {}, "max_tokens": 1024, "workers": None}


def _judge_url() -> str:
    return os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1")


def _judge_key() -> str | None:
    return os.getenv("JUDGE_API_KEY") or os.getenv("GROQ_API_KEY")


def _judge_llm(model: str):
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    fam = _judge_family(model)
    return LangchainLLMWrapper(ChatOpenAI(
        model=model, base_url=_judge_url(), api_key=_judge_key(), temperature=0,
        max_tokens=int(os.getenv("JUDGE_MAX_TOKENS") or fam["max_tokens"]),
        max_retries=2, timeout=180, extra_body=fam["extra"] or None,
    ))


def judge_quota(model: str) -> str | None:
    """Tiny probe call. Returns None if the judge can be used now, or Groq's message
    if its daily quota is used up. Waits out per-minute limits."""
    fam = _judge_family(model)
    # Groq's daily limit is a rolling window checked against input + max_tokens, so ask for as many
    # tokens as a real judge call would; the answer itself stays a few tokens long.
    probe_tokens = 16 if fam["workers"] == 1 else fam["max_tokens"]
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": probe_tokens, **fam["extra"]}
    for _ in range(4):
        try:
            r = httpx.post(f"{_judge_url()}/chat/completions", json=body, timeout=60,
                           headers={"Authorization": f"Bearer {_judge_key()}"})
        except httpx.HTTPError as e:
            return f"cannot reach judge API: {e}"
        if r.status_code < 400:
            return None
        msg = r.text
        try:
            msg = r.json()["error"]["message"]
        except Exception:  # noqa: BLE001
            pass
        if r.status_code == 429 and "per day" not in msg:
            try:
                wait = float(r.headers.get("retry-after") or 20)
            except ValueError:
                wait = 20
            time.sleep(min(wait, 60))
            continue
        if r.status_code == 400 and "max_tokens" in msg:
            return None  # probe too small for a reasoning model - quota is fine
        return msg
    return None


def _trim_examples(metric, keep: int = 1):
    """Ragas prompts carry 1-3 long few-shot examples; one is enough and saves tokens."""
    try:
        prompts = metric.get_prompts()
        for p in prompts.values():
            p.examples = p.examples[:keep]
        metric.set_prompts(**prompts)
    except Exception:  # noqa: BLE001
        pass
    return metric


# qwen on the free tier can only produce <1000 output tokens per call (OTPM limit), which is too
# little for the statement-heavy metrics (faithfulness, recall, correctness) - it truncates.
SHORT_OUTPUT_METRICS = {"answer_relevancy", "context_precision"}


def _can_judge(model: str, metric: str) -> bool:
    return metric in SHORT_OUTPUT_METRICS or _judge_family(model)["workers"] != 1


def assign_judges(metrics: list[str], models: list[str]) -> dict[str, str]:
    load = {m: 0 for m in models}
    out = {}
    for met in sorted(metrics, key=lambda m: -WEIGHT[m]):
        able = [m for m in models if _can_judge(m, met)] or models
        short = [m for m in able if _judge_family(m)["workers"] == 1]
        # short-output metrics go to the output-limited model (qwen) when there is one: it has no
        # reasoning tokens, so its daily quota goes much further; the rest go to the gpt-oss judges
        model = min(short or able, key=lambda m: load[m])
        out[met] = model
        load[model] += WEIGHT[met]
    return out


def _metric(name: str):
    from ragas.metrics import AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    return _trim_examples({
        "faithfulness": Faithfulness, "answer_relevancy": lambda: ResponseRelevancy(strictness=1),
        "context_precision": LLMContextPrecisionWithReference, "context_recall": LLMContextRecall,
        "answer_correctness": AnswerCorrectness,
    }[name]())


def run_ragas(rows: list[dict], metrics: list[str], judges: list[str], workers: int, ctx_chars: int,
              cache_path: pathlib.Path, batch: int = 8):
    from langchain_community.embeddings import FastEmbedEmbeddings
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper

    cache: dict[tuple, float] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            c = json.loads(line)
            cache[(c["key"], c["metric"])] = c["score"]

    samples = []
    for r in rows:
        ctxs = [c[:ctx_chars] if ctx_chars else c for c in (r["resp"].get("contexts") or [])] or [""]
        s = {"user_input": r["q"]["question"], "response": r["resp"].get("answer", ""),
             "retrieved_contexts": ctxs, "reference": r["q"]["reference_answer"]}
        key = hashlib.sha1(json.dumps(s, sort_keys=True).encode()).hexdigest()
        samples.append((r["q"], s, key, bool(r["resp"].get("abstained"))))

    def eligible(met):
        return [(q, s, k) for q, s, k, abst in samples if not (abst and met in ANSWERED_ONLY)]

    emb = None
    if {"answer_relevancy", "answer_correctness"} & set(metrics):  # only these need embeddings
        emb = LangchainEmbeddingsWrapper(FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5", cache_dir=os.getenv("FASTEMBED_CACHE_PATH")))
    plan = assign_judges(metrics, judges)
    print("judge assignment:", plan)
    out_of_quota: dict[str, str] = {}
    for met in metrics:
        model = plan[met]
        todo = [t for t in eligible(met) if (t[2], met) not in cache]
        if not todo:
            print(f"[ragas] {met}: all {len(eligible(met))} done")
            continue
        if model in out_of_quota:
            print(f"[ragas] {met}: skipped, {model} has no quota left today")
            continue
        w = _judge_family(model)["workers"] or workers
        print(f"[ragas] {met}: {len(todo)} to score with {model} ({len(eligible(met)) - len(todo)} done)")
        llm = _judge_llm(model)
        failed = 0
        for i in range(0, len(todo), batch):
            msg = judge_quota(model)
            if msg:
                out_of_quota[model] = msg
                print(f"[ragas] {met}: stopping - {model} daily quota used up. Groq says: {msg[:220]}")
                break
            part = todo[i:i + batch]
            res = evaluate(EvaluationDataset.from_list([s for _, s, _ in part]), metrics=[_metric(met)], llm=llm,
                           embeddings=emb, run_config=RunConfig(max_workers=w, timeout=240, max_retries=4, max_wait=60),
                           show_progress=False, raise_exceptions=False)
            df = res.to_pandas()
            col = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")][0]
            ok = 0
            with cache_path.open("a") as f:
                for (q, _, k), v in zip(part, list(df[col])):
                    if v is not None and not (isinstance(v, float) and math.isnan(v)):
                        cache[(k, met)] = float(v)
                        f.write(json.dumps({"id": q["id"], "metric": met, "key": k, "score": float(v), "judge": model}) + "\n")
                        ok += 1
            failed += len(part) - ok
            if ok == 0:
                out_of_quota[model] = "every call in the last batch failed (usually the daily token limit)"
                print(f"[ragas] {met}: stopping - nothing in this batch could be scored with {model} (daily limit?). Rerun later.")
                break
            left = len([t for t in eligible(met) if (t[2], met) not in cache])
            print(f"[ragas] {met}: {len(eligible(met)) - left}/{len(eligible(met))} done"
                  + (f" ({len(part) - ok} failed in this batch)" if ok < len(part) else ""))
        if failed:
            print(f"[ragas] {met}: {failed} samples failed - rerun the same command to retry them.")

    per_q, by_cat = [], defaultdict(lambda: defaultdict(list))
    overall = defaultdict(list)
    for q, _, k, abst in samples:
        row = {"id": q["id"], "category": q["category"], "abstained": abst}
        for met in metrics:
            v = None if (abst and met in ANSWERED_ONLY) else cache.get((k, met))
            row[met] = v
            if v is not None:
                overall[met].append(v)
                by_cat[q["category"]][met].append(v)
        per_q.append(row)
    summary = {
        "overall": {m: (statistics.mean(v) if v else None) for m, v in ((m, overall[m]) for m in metrics)},
        "coverage": {m: f"{len(overall[m])}/{len(eligible(m))}" for m in metrics},
        "complete": all(len(overall[m]) == len(eligible(m)) for m in metrics),
        "out_of_quota": out_of_quota or None,
        "note": "faithfulness and answer_relevancy are scored on answered (non-abstained) questions only",
        "by_category": {c: {m: statistics.mean(v) for m, v in d.items()} for c, d in by_cat.items()},
        "judges": plan, "judge_context_chars": ctx_chars,
    }
    return summary, per_q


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
    ap.add_argument("--limit", type=int, default=None, help="first N questions (debugging)")
    ap.add_argument("--sample", type=int, default=None, help="stratified sample of N answerable questions (+2 unanswerable, +2 irrelevant)")
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="no LLM at all: retrieval metrics, similarity-threshold abstention and retrieval latency")
    ap.add_argument("--metrics", default=os.getenv("EVAL_METRICS", ",".join(ALL_METRICS)))
    ap.add_argument("--judge-models", default=os.getenv("JUDGE_MODELS", os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b,qwen/qwen3.8-27b")))
    ap.add_argument("--judge-context-chars", type=int, default=int(os.getenv("JUDGE_CONTEXT_CHARS", "2500")), help="trim each context for the judge (0 = no trim)")
    ap.add_argument("--workers", type=int, default=2, help="parallel judge calls (keep low on the free tier)")
    ap.add_argument("--batch", type=int, default=8, help="judge samples per batch (scores are saved after each batch)")
    ap.add_argument("--delay", type=float, default=float(os.getenv("EVAL_DELAY", "0.5")), help="seconds between queries")
    ap.add_argument("--fresh", action="store_true", help="ignore saved answers and re-ask every question")
    ap.add_argument("--out", default=str(ROOT / "results" / "eval"))
    args = ap.parse_args()

    qs = select_questions([json.loads(l) for l in open(args.questions)], args.sample, args.limit)
    out = pathlib.Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"collection": args.collection or "default", "top_k": args.top_k, "rerank": args.rerank, "threshold": args.threshold}
    if args.retrieval_only:
        cfg["retrieval_only"] = True
        args.no_ragas = True
    cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]

    saved = {}
    ans_path = out / "answers.jsonl"
    if ans_path.exists() and not args.fresh:
        for line in ans_path.read_text().splitlines():
            d = json.loads(line)
            if d.get("cfg") == cfg_hash and not d["resp"].get("error"):
                saved[d["id"]] = d["resp"]

    rows = []
    with httpx.Client(timeout=120) as c:
        for i, q in enumerate(qs, 1):
            if q["id"] in saved:
                rows.append({"q": q, "resp": saved[q["id"]]})
                print(f"[{i:02d}/{len(qs)}] {q['category']:<12} saved")
                continue
            if args.retrieval_only:
                resp = retrieve_only(c, args.api, q, args)
                rows.append({"q": q, "resp": resp})
                with ans_path.open("a") as f:
                    f.write(json.dumps({"id": q["id"], "cfg": cfg_hash, "category": q["category"], "question": q["question"], "resp": resp}) + "\n")
                status = "ERR" if resp.get("error") else ("ABSTAIN" if resp.get("abstained") else "ok")
                print(f"[{i:02d}/{len(qs)}] {q['category']:<12} {status:<8} {resp.get('client_latency_ms', 0):7.0f} ms  {q['question'][:60]}")
                continue
            resp = ask(c, args.api, q, args)
            try:
                rr = c.post(f"{args.api}/retrieval/retrieve", json={"query": q["question"], "top_k": args.top_k, "rerank": args.rerank,
                                                                     "use_cache": False, **({"collection": args.collection} if args.collection else {})})
                resp["retrieved"] = [{"doc_name": ch["doc_name"], "page": ch.get("page"), "score": ch["score"]} for ch in rr.json()["chunks"]]
            except Exception:  # noqa: BLE001
                resp["retrieved"] = []
            rows.append({"q": q, "resp": resp})
            with ans_path.open("a") as f:
                f.write(json.dumps({"id": q["id"], "cfg": cfg_hash, "category": q["category"], "question": q["question"], "resp": resp}) + "\n")
            status = "ERR" if resp.get("error") else ("ABSTAIN" if resp.get("abstained") else "ok")
            print(f"[{i:02d}/{len(qs)}] {q['category']:<12} {status:<8} {resp.get('client_latency_ms', 0):7.0f} ms  {q['question'][:60]}")
            time.sleep(args.delay)

    ok = [r for r in rows if not r["resp"].get("error")]
    answerable = [r for r in ok if r["q"]["answerable"]]
    neg = [r for r in ok if not r["q"]["answerable"]]
    lat = [r["resp"]["client_latency_ms"] for r in ok if "client_latency_ms" in r["resp"]]
    llm_lat = [r["resp"]["timings_ms"].get("llm") for r in ok if r["resp"].get("timings_ms", {}).get("llm")]
    summary = {
        "name": args.name, "config": cfg, "retrieval_only": bool(args.retrieval_only), "n_questions": len(qs), "sampled": bool(args.sample), "n_errors": len(rows) - len(ok),
        "latency_ms": {"avg": statistics.mean(lat) if lat else None, "p50": pct(lat, 50), "p95": pct(lat, 95), "max": max(lat) if lat else None},
        "llm_latency_ms_avg": statistics.mean(llm_lat) if llm_lat else None,
        "tokens": {"input": sum(r["resp"].get("usage", {}).get("input_tokens", 0) for r in ok),
                   "output": sum(r["resp"].get("usage", {}).get("output_tokens", 0) for r in ok)},
        "cost_usd": sum(r["resp"].get("cost_usd", 0) or 0 for r in ok),
        "abstention": {
            "correct_abstention_unanswerable": _rate([r for r in neg if r["q"]["category"] == "unanswerable"]),
            "correct_abstention_irrelevant": _rate([r for r in neg if r["q"]["category"] == "irrelevant"]),
            "false_abstention_answerable": _rate(answerable),
        },
        "retrieval": retrieval_metrics(answerable),
    }
    if not args.no_ragas and answerable:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        judges = [m.strip() for m in args.judge_models.split(",") if m.strip()]
        scores, per_q = run_ragas(answerable, metrics, judges, args.workers, args.judge_context_chars, out / "ragas_cache.jsonl", args.batch)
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
