"""Builds results/experiments.md (+ charts) from results/eval_sweep/*/summary.json.
Usage: python eval/report.py [results-subdir]   (default eval_sweep)"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys

EV = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "eval_sweep")
PREFIX = "experiments" if EV.name == "eval_sweep" else EV.name
ORDER = ["baseline", "c256", "c1024", "o0", "o20", "k3", "k10", "rerank"]

rows = []
for d in sorted(EV.glob("*/summary.json"), key=lambda p: ORDER.index(p.parent.name) if p.parent.name in ORDER else 99):
    s = json.loads(d.read_text())
    if s.get("n_errors") and s["n_errors"] >= s.get("n_questions", 0):
        print(f"skipping {s['name']}: every query failed")
        continue
    rg = s.get("ragas", {}).get("overall", {})
    rows.append({
        "name": s["name"], "collection": s["config"]["collection"], "k": s["config"]["top_k"], "rerank": s["config"]["rerank"],
        "faith": rg.get("faithfulness"), "relev": rg.get("answer_relevancy"), "prec": rg.get("context_precision"),
        "recall": rg.get("context_recall"), "correct": rg.get("answer_correctness"),
        "doc_hit": s["retrieval"]["doc_hit_rate"], "page_hit": s["retrieval"]["page_hit_rate"], "mrr": s["retrieval"]["page_mrr"], "pprec": s["retrieval"].get("page_precision_at_k"),
        "abst_u": s["abstention"]["correct_abstention_unanswerable"], "abst_i": s["abstention"]["correct_abstention_irrelevant"],
        "false_abst": s["abstention"]["false_abstention_answerable"],
        "ronly": s.get("retrieval_only", False), "lat": s["latency_ms"]["avg"], "p95": s["latency_ms"]["p95"], "tok_in": s["tokens"]["input"], "cost": s["cost_usd"],
    })

f = lambda v, d=2: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
lines = ["# Experiment results (measured)", "",
         "| Config | Collection | k | Rerank | Faithfulness | Relevancy | Ctx precision (LLM) | Ctx recall | Correctness | Page precision@k | Page hit@k | MRR | Abstain (unans.) | Abstain (irrel.) | False abstain | Avg latency (s) | P95 (s) | Input tokens | Cost (USD) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['name']} | {r['collection']} | {r['k']} | {r['rerank']} | {f(r['faith'])} | {f(r['relev'])} | {f(r['prec'])} | {f(r['recall'])} | {f(r['correct'])} | "
                 f"{f(r['pprec'])} | {f(r['page_hit'])} | {f(r['mrr'])} | {f(r['abst_u'])} | {f(r['abst_i'])} | {f(r['false_abst'])} | "
                 f"{f((r['lat'] or 0) / 1000)} | {f((r['p95'] or 0) / 1000)} | {r['tok_in']} | {f(r['cost'], 5)} |")
if rows and all(r["ronly"] for r in rows):
    lines += ["", "Retrieval-only sweep (no LLM): all 40 answerable questions per config. Abstention = top similarity below the "
              "gateway threshold. Latency = retrieval (+ rerank) only. Ragas scores are from the baseline run (results/eval/baseline)."]
(EV.parent / f"{PREFIX}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

if rows:
    metrics = [("faith", "Faithfulness"), ("relev", "Relevancy"), ("prec", "Ctx precision"), ("recall", "Ctx recall"), ("correct", "Correctness")]
    title = "Ragas metrics per configuration"
    if all(r[k] is None for r in rows for k, _ in metrics):
        metrics = [("doc_hit", "Doc hit@k"), ("page_hit", "Page hit@k"), ("mrr", "Page MRR"), ("pprec", "Page precision@k")]
        title = "Retrieval quality per configuration"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(metrics)
    for i, (k, label) in enumerate(metrics):
        ax.bar([x + i * w for x in range(len(rows))], [r[k] or 0 for r in rows], w, label=label)
    ax.set_xticks([x + 0.4 - w / 2 for x in range(len(rows))], [r["name"] for r in rows])
    ax.set_ylim(0, 1); ax.set_ylabel("score"); ax.set_title(title); ax.legend(ncol=5, fontsize=8)
    fig.tight_layout(); fig.savefig(EV.parent / f"{PREFIX}_quality.png", dpi=130)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([r["name"] for r in rows], [(r["lat"] or 0) / 1000 for r in rows], label="avg")
    ax.plot([r["name"] for r in rows], [(r["p95"] or 0) / 1000 for r in rows], "ko-", label="P95")
    ax.set_ylabel("seconds"); ax.set_title("Retrieval latency per configuration" if all(r["ronly"] for r in rows) else "End-to-end latency per configuration"); ax.legend()
    fig.tight_layout(); fig.savefig(EV.parent / f"{PREFIX}_latency.png", dpi=130)
