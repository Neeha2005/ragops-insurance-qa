"""Comparative graphs from results/load/<mode>/summary.csv."""
import argparse
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="mock")
mode = ap.parse_args().mode
d = ROOT / "results" / "load" / mode
rows = list(csv.DictReader(open(d / "summary.csv")))
reps = sorted({int(r["replicas"]) for r in rows})

panels = [("rps", "Throughput (req/s)"), ("avg_ms", "Average latency (ms)"), ("p95_ms", "P95 latency (ms)"), ("error_rate", "Error rate")]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (key, title) in zip(axes.flat, panels):
    for n in reps:
        pts = sorted((int(r["users"]), float(r[key])) for r in rows if int(r["replicas"]) == n)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"{n} replica(s)")
    ax.set_title(title); ax.set_xlabel("concurrent users"); ax.grid(alpha=.3); ax.legend()
fig.suptitle(f"Load test – {'simulated LLM (infrastructure)' if mode == 'mock' else 'real Groq LLM (end-to-end)'}")
fig.tight_layout(); fig.savefig(d / "load_comparison.png", dpi=130)

cpu_keys = [k for k in rows[0] if k.startswith("cpu_")]
if cpu_keys:
    peak = max(int(r["users"]) for r in rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(reps)
    for i, n in enumerate(reps):
        r = next(r for r in rows if int(r["replicas"]) == n and int(r["users"]) == peak)
        ax.bar([x + i * w for x in range(len(cpu_keys))], [float(r[k] or 0) for k in cpu_keys], w, label=f"{n} replica(s)")
    ax.set_xticks([x + 0.4 - w / 2 for x in range(len(cpu_keys))], [k[4:] for k in cpu_keys])
    ax.set_ylabel("CPU % (sum over replicas)"); ax.set_title(f"CPU per service at {peak} users"); ax.legend()
    fig.tight_layout(); fig.savefig(d / "cpu_by_service.png", dpi=130)
print("charts written to", d)
