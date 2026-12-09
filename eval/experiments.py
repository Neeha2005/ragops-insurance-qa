"""Parameter experiments (one factor at a time around a baseline).

Baseline: chunk 512 tokens, overlap 10 %, top-k 5, no reranking.
  chunk size : 256 / 512 / 1024        (overlap 10 %, k 5)
  overlap    : 0 % / 10 % / 20 %       (chunk 512, k 5)
  top-k      : 3 / 5 / 10              (chunk 512, overlap 10 %)
  reranking  : off / on (k 5, 20 candidates, cross-encoder)

Each chunking variant is indexed into its own Qdrant collection through the
normal ingestion pipeline, so the online system keeps serving during indexing.

Free-tier budget: every config is evaluated on a stratified sample of 20
answerable questions (+4 negatives) with 4 Ragas metrics; scores are cached,
so a rerun after hitting the daily token limit continues where it stopped.

Usage:
  python eval/experiments.py                 # index + evaluate everything
  python eval/experiments.py --only k3,k10   # subset
  python eval/experiments.py --skip-index --no-ragas
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
INGEST = os.getenv("INGEST_API", "http://localhost:8001")
API = os.getenv("RAG_API", "http://localhost:8080")

CONFIGS = {
    "baseline": {"chunk": 512, "overlap": 0.1, "k": 5, "rerank": False},
    "c256":     {"chunk": 256, "overlap": 0.1, "k": 5, "rerank": False},
    "c1024":    {"chunk": 1024, "overlap": 0.1, "k": 5, "rerank": False},
    "o0":       {"chunk": 512, "overlap": 0.0, "k": 5, "rerank": False},
    "o20":      {"chunk": 512, "overlap": 0.2, "k": 5, "rerank": False},
    "k3":       {"chunk": 512, "overlap": 0.1, "k": 3, "rerank": False},
    "k10":      {"chunk": 512, "overlap": 0.1, "k": 10, "rerank": False},
    "rerank":   {"chunk": 512, "overlap": 0.1, "k": 5, "rerank": True},
}


def coll(c: dict) -> str:
    return f"policies_c{c['chunk']}_o{int(c['overlap'] * 100)}"


def index(collection: str, chunk: int, overlap: float) -> None:
    r = httpx.post(f"{INGEST}/ingest/directory", json={"path": "/data/raw", "collection": collection, "chunk_size": chunk, "overlap": overlap}, timeout=30)
    r.raise_for_status()
    ids = r.json()["job_ids"]
    print(f"indexing {collection}: {len(ids)} jobs")
    while True:
        st = [httpx.get(f"{INGEST}/jobs/{i}", timeout=10).json()["status"] for i in ids]
        if all(s not in ("queued", "processing") for s in st):
            print(f"  done: {st}")
            return
        time.sleep(3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-index", action="store_true")
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="no LLM tokens at all: all 40 answerable questions, retrieval metrics + retrieval latency")
    ap.add_argument("--workers", default="2")
    ap.add_argument("--sample", default="20", help="answerable questions per config (0 = all 40)")
    ap.add_argument("--metrics", default="faithfulness,answer_relevancy,context_recall,answer_correctness",
                    help="Ragas metrics for the sweep (LLM context precision is replaced by the free page-level precision@k)")
    args = ap.parse_args()
    names = [n for n in CONFIGS if not args.only or n in args.only.split(",")]

    if not args.skip_index:
        for c in {coll(CONFIGS[n]): CONFIGS[n] for n in names}.items():
            index(c[0], c[1]["chunk"], c[1]["overlap"])

    if any(CONFIGS[n]["rerank"] for n in names):
        # first rerank call downloads the cross-encoder (~80 MB) into a shared volume; warm every replica
        print("warming up reranker (first time downloads ~80 MB)...")
        for _ in range(8):
            httpx.post(f"{API}/embedding/rerank", json={"query": "warm up", "documents": ["a", "b"]}, timeout=600)

    for n in names:
        c = CONFIGS[n]
        cmd = [sys.executable, str(ROOT / "eval" / "run_eval.py"), "--name", n, "--collection", coll(c), "--top-k", str(c["k"]),
               "--workers", args.workers, "--metrics", args.metrics, "--out", str(ROOT / "results" / "eval_sweep")]
        if args.retrieval_only:
            cmd.append("--retrieval-only")
        elif args.sample and args.sample != "0":
            cmd += ["--sample", args.sample]
        if c["rerank"]:
            cmd.append("--rerank")
        if args.no_ragas:
            cmd.append("--no-ragas")
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=False)  # one failing config (e.g. quota) must not stop the others

    subprocess.run([sys.executable, str(ROOT / "eval" / "report.py")], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
