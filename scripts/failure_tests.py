"""Reliability & fault-tolerance tests (assignment section 9).

Runs against the live Docker Compose stack and writes
results/failure_tests.md with PASS/FAIL and measured evidence.

  python scripts/failure_tests.py            # all scenarios
  python scripts/failure_tests.py --only llm,dup
  python scripts/failure_tests.py --only embedding,qdrant,load --mock   # simulated LLM
--mock runs the scenarios with the simulated LLM, so that a used-up Groq quota
(429 -> 503) is not mistaken for an infrastructure failure. Re-running some
scenarios keeps the other rows already in results/failure_tests.md.
Scenarios: embedding, qdrant, llm, invalid, dup, load, abstain
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import subprocess
import sys
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = os.getenv("RAG_API", "http://localhost:8080")
INGEST = os.getenv("INGEST_API", "http://localhost:8001")
Q = "What risks are covered under the motor insurance policy?"
results: list[dict] = []
GEN_ENV: dict = {}  # generation settings to restore after the LLM-outage scenario


def dc(*args: str, env: dict | None = None) -> str:
    p = subprocess.run(["docker", "compose", *args], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})
    return p.stdout + p.stderr


def containers(service: str) -> list[str]:
    return [c for c in dc("ps", "-q", service).split() if c]


def burst(n: int, question: str = Q, workers: int = 8, **extra) -> dict:
    def one(_):
        t = time.perf_counter()
        try:
            r = httpx.post(f"{API}/query", json={"question": question, "use_cache": False, **extra}, timeout=90)
            return r.status_code, (time.perf_counter() - t) * 1000, r
        except httpx.HTTPError as e:
            return 0, (time.perf_counter() - t) * 1000, e
    with cf.ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, range(n)))
    codes = [c for c, *_ in out]
    lat = sorted(l for _, l, _ in out)
    return {"n": n, "ok": codes.count(200), "codes": {str(c): codes.count(c) for c in set(codes)},
            "p95_ms": round(lat[int(0.95 * (len(lat) - 1))]), "last": out[-1][2]}


def record(name: str, expected: str, passed: bool, evidence: str) -> None:
    results.append({"scenario": name, "expected": expected, "result": "PASS" if passed else "FAIL", "evidence": evidence})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {evidence}")


def wait_ready(timeout: int = 120) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(f"{API}/ready", timeout=3).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)


def t_embedding() -> None:
    dc("up", "-d", "--no-build", "--no-deps", "--scale", "embedding=2", "embedding")
    time.sleep(8)
    ids = containers("embedding")
    victim = ids[0]
    subprocess.run(["docker", "kill", victim], capture_output=True)
    time.sleep(1)
    b = burst(30)
    subprocess.run(["docker", "start", victim], capture_output=True)
    record("Embedding replica fails" + MODE_TAG(), "Route requests to available replicas",
           b["ok"] == b["n"], f"killed 1 of {len(ids)} embedding replicas; {b['ok']}/{b['n']} queries succeeded, codes={b['codes']}, p95={b['p95_ms']} ms")


def t_qdrant() -> None:
    before = burst(10)
    dc("stop", "qdrant3")
    time.sleep(3)
    b = burst(30)
    dc("start", "qdrant3")
    record("Qdrant node fails" + MODE_TAG(), "Continue retrieval where replication permits",
           b["ok"] == b["n"], f"stopped qdrant3 (3 shards x RF 2); {b['ok']}/{b['n']} queries succeeded (baseline {before['ok']}/{before['n']}), p95={b['p95_ms']} ms")


def t_llm() -> None:
    dc("up", "-d", "--no-build", "--no-deps", "generation", env={"LLM_MODE": "groq", "LLM_BASE_URL": "http://llm-down.invalid/v1", "LLM_MAX_RETRIES": "3"})
    wait_ready()
    time.sleep(5)
    t = time.perf_counter()
    # score_threshold=0 guarantees the request reaches the LLM stage
    r = httpx.post(f"{API}/query", json={"question": Q, "use_cache": False, "score_threshold": 0.0}, timeout=90)
    el = (time.perf_counter() - t) * 1000
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    logs = dc("logs", "--since", "2m", "generation")
    retries = logs.count('"llm retry"')
    dc("up", "-d", "--no-build", "--no-deps", "generation", env=GEN_ENV)  # restore previous configuration
    wait_ready()
    record("LLM API unavailable", "Bounded retries and graceful error response",
           r.status_code == 503 and "error" in body and el < 60000,
           f"HTTP {r.status_code} in {el:.0f} ms, Retry-After={r.headers.get('retry-after')}, body={json.dumps(body)[:160]}, retry log lines={retries}")


def _job(job_id: str, timeout: int = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = httpx.get(f"{INGEST}/jobs/{job_id}", timeout=5).json()
        if j["status"] not in ("queued", "processing"):
            return j
        time.sleep(1)
    return j


def t_invalid() -> None:
    files = {"corrupt.pdf": b"%PDF-1.7 this is not really a pdf", "empty.txt": b"", "malware.exe": b"MZ\x90\x00"}
    out = []
    for name, data in files.items():
        jid = httpx.post(f"{INGEST}/documents", files={"file": (name, data)}, timeout=30).json()["job_id"]
        out.append((name, _job(jid)))
    alive = all(c for c in containers("ingestion-worker"))
    good = httpx.post(f"{INGEST}/documents", files={"file": ("health-check.txt", f"Health check document {time.time()} for ingestion.".encode())}, timeout=30).json()["job_id"]
    gj = _job(good)
    ok = all(j["status"] == "failed" for _, j in out) and gj["status"] == "indexed" and alive
    record("Invalid document uploaded", "Log failure without crashing ingestion", ok,
           "; ".join(f"{n}: {j['status']} ({j.get('error', '')[:60]})" for n, j in out) + f"; next valid doc -> {gj['status']}")


def t_dup() -> None:
    raw = sorted((ROOT / "data" / "raw").glob("*.pdf"))
    src = raw[0] if raw else None
    data = src.read_bytes() if src else b"Duplicate test document about motor insurance cover."
    name = src.name if src else "dup.txt"
    j1 = _job(httpx.post(f"{INGEST}/documents", files={"file": (name, data)}, timeout=60).json()["job_id"], 600)
    j2 = _job(httpx.post(f"{INGEST}/documents", files={"file": (name, data)}, timeout=60).json()["job_id"], 120)
    record("Duplicate document uploaded", "Prevent duplicate indexing", j2["status"] == "duplicate",
           f"first upload: {j1['status']}; second upload: {j2['status']} ({j2.get('result', '')[:90]})")


def MODE_TAG() -> str:
    return " (simulated LLM)" if GEN_ENV.get("LLM_MODE") == "mock" else ""


def t_load() -> None:
    b = burst(300, workers=150)
    codes = b["codes"]
    shed = codes.get("503", 0)
    crashed = codes.get("0", 0) + codes.get("500", 0) + codes.get("502", 0)
    wait_ready()
    still_up = httpx.get(f"{API}/health", timeout=5).status_code == 200
    record("High concurrent load" + MODE_TAG(), "Load balancing or controlled backpressure", crashed == 0 and still_up,
           f"300 requests from 150 concurrent clients: codes={codes} (503 = shed with Retry-After: {shed}), p95={b['p95_ms']} ms, service healthy afterwards={still_up}")


def t_abstain() -> None:
    qs = ["Does travel insurance cover damage to a spacecraft?", "What is the price of Bitcoin today?", "Who won the 2022 FIFA World Cup?"]
    res = [httpx.post(f"{API}/query", json={"question": q, "use_cache": False}, timeout=90).json() for q in qs]
    record("Relevant context unavailable", "Abstain rather than generate unsupported answers",
           all(r.get("abstained") for r in res), "; ".join(f"'{q[:35]}' -> abstained={r.get('abstained')} ({r.get('abstain_reason')})" for q, r in zip(qs, res)))


TESTS = {"embedding": t_embedding, "qdrant": t_qdrant, "llm": t_llm, "invalid": t_invalid, "dup": t_dup, "load": t_load, "abstain": t_abstain}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--mock", action="store_true", help="use the simulated LLM (Groq quota independent)")
    args = ap.parse_args()
    if args.mock:
        GEN_ENV["LLM_MODE"] = "mock"
        print("switching generation to the simulated LLM ...")
        dc("up", "-d", "--no-build", "--no-deps", "generation", env=GEN_ENV)
        time.sleep(5)
    wait_ready()
    for name, fn in TESTS.items():
        if args.only and name not in args.only.split(","):
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            record(name, "-", False, f"test error: {type(e).__name__}: {e}")
        wait_ready()
    if args.mock:
        print("switching generation back to the settings in .env ...")
        GEN_ENV.clear()
        dc("up", "-d", "--no-build", "--no-deps", "generation")
        wait_ready()
    out = ROOT / "results" / "failure_tests.md"
    out.parent.mkdir(exist_ok=True)
    order = ["Embedding replica fails", "Qdrant node fails", "LLM API unavailable", "Invalid document uploaded",
             "Duplicate document uploaded", "High concurrent load", "Relevant context unavailable"]
    new = {r["scenario"].replace(" (simulated LLM)", ""): r for r in results}
    if out.exists():  # keep rows of scenarios not re-run this time
        for line in out.read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 4 and cells[2] in ("PASS", "FAIL"):
                base = cells[0].replace(" (simulated LLM)", "")
                if base not in new:
                    new[base] = {"scenario": cells[0], "expected": cells[1], "result": cells[2], "evidence": cells[3]}
    results[:] = sorted(new.values(), key=lambda r: order.index(r["scenario"].replace(" (simulated LLM)", ""))
                        if r["scenario"].replace(" (simulated LLM)", "") in order else 99)
    lines = ["# Reliability and fault-tolerance test results", "", f"Run at {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             "| Scenario | Expected behaviour | Result | Evidence |", "|---|---|---|---|"]
    lines += [f"| {r['scenario']} | {r['expected']} | {r['result']} | {r['evidence'].replace('|', '/')} |" for r in results]
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out)
    return 0 if all(r["result"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
