"""Runs the scalability matrix: replicas x concurrent users.

For each replica count (1, 2, 4) the stateless online services (gateway,
retrieval, embedding, generation) are scaled with `docker compose --scale`,
then Locust runs headless for each workload (1, 10, 25, 50, 100 users).
CPU/memory per service is sampled with `docker stats` during every run.

  python loadtest/run_matrix.py --mode mock    # simulated LLM: infrastructure scaling
  python loadtest/run_matrix.py --mode real --users 1,5,10 --duration 60   # real Groq (rate limited!)

Results: results/load/<mode>/summary.csv (+ raw Locust CSVs). Plot with
python loadtest/plot.py --mode mock
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from collections import defaultdict

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCALED = ["gateway", "retrieval", "embedding", "generation"]
API = os.getenv("RAG_API", "http://localhost:8080")


def sh(cmd: list[str], env: dict | None = None) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, env={**os.environ, **(env or {})}).stdout


def scale(n: int, mode: str) -> None:
    env = {"LLM_MODE": "mock" if mode == "mock" else "groq"}
    args = ["docker", "compose", "up", "-d", "--no-build", "--no-deps"]
    for s in SCALED:
        args += ["--scale", f"{s}={n}"]
    args += SCALED
    print(f"== scaling online services to {n} replica(s), LLM_MODE={env['LLM_MODE']}")
    sh(args, env)
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            if httpx.get(f"{API}/ready", timeout=3).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    time.sleep(10)  # let nginx re-resolve DNS and prometheus discover replicas


def sample_stats(stop: threading.Event, out: list) -> None:
    while not stop.is_set():
        try:
            raw = sh(["docker", "stats", "--no-stream", "--format", "{{json .}}"])
            agg = defaultdict(lambda: {"cpu": 0.0, "mem_mb": 0.0})
            for line in raw.splitlines():
                d = json.loads(line)
                name = d["Name"]
                svc = name.removeprefix("ragops-").rsplit("-", 1)[0]
                agg[svc]["cpu"] += float(d["CPUPerc"].rstrip("%") or 0)
                mem = d["MemUsage"].split("/")[0].strip()
                unit = 1 / 1024 if mem.endswith("KiB") else (1024 if mem.endswith("GiB") else 1)
                agg[svc]["mem_mb"] += float(mem.rstrip("KMGiB")) * unit
            out.append(dict(agg))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(3)


def run_locust(users: int, duration: str, prefix: pathlib.Path) -> dict:
    cmd = [sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--headless", "--host", API,
           "-u", str(users), "-r", str(max(1, users // 5)), "--run-time", duration, "--csv", str(prefix), "--only-summary"]
    stop, samples = threading.Event(), []
    t = threading.Thread(target=sample_stats, args=(stop, samples), daemon=True)
    t.start()
    subprocess.run(cmd, cwd=ROOT, check=False, capture_output=True)
    stop.set()
    t.join()
    with open(f"{prefix}_stats.csv") as f:
        agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    n = int(agg["Request Count"]) or 1
    res = {
        "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
        "error_rate": int(agg["Failure Count"]) / n, "rps": float(agg["Requests/s"]),
        "avg_ms": float(agg["Average Response Time"]), "p50_ms": float(agg["50%"]), "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
    }
    if samples:
        for svc in ["gateway", "retrieval", "embedding", "generation", "qdrant1", "lb"]:
            vals = [s[svc] for s in samples if svc in s]
            if vals:
                res[f"cpu_{svc}"] = round(sum(v["cpu"] for v in vals) / len(vals), 1)
                res[f"mem_{svc}_mb"] = round(sum(v["mem_mb"] for v in vals) / len(vals), 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    ap.add_argument("--replicas", default="1,2,4")
    ap.add_argument("--users", default="1,10,25,50,100")
    ap.add_argument("--duration", default="60s")
    args = ap.parse_args()
    out = ROOT / "results" / "load" / args.mode
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for n in map(int, args.replicas.split(",")):
        scale(n, args.mode)
        for u in map(int, args.users.split(",")):
            print(f"   locust: {u} users x {args.duration} ...", flush=True)
            r = run_locust(u, args.duration, out / "raw" / f"r{n}_u{u}")
            r.update({"replicas": n, "users": u})
            rows.append(r)
            print(f"   -> {r['rps']:.1f} req/s, avg {r['avg_ms']:.0f} ms, p95 {r['p95_ms']:.0f} ms, errors {r['error_rate']:.1%}")
            time.sleep(5)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("replicas", "users"), k))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "summary.csv")
    # restore default replica counts/config from .env (only the stateless services:
    # never run a full `up` from inside the tools container, bind mounts would break)
    sh(["docker", "compose", "up", "-d", "--no-build", "--no-deps", *SCALED])
    return 0


if __name__ == "__main__":
    sys.exit(main())
