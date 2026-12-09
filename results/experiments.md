# Experiment results (measured)

| Config | Collection | k | Rerank | Faithfulness | Relevancy | Ctx precision (LLM) | Ctx recall | Correctness | Page precision@k | Page hit@k | MRR | Abstain (unans.) | Abstain (irrel.) | False abstain | Avg latency (s) | P95 (s) | Input tokens | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | policies_c512_o10 | 5 | False | - | - | - | - | - | 0.22 | 0.72 | 0.44 | 0.00 | 1.00 | 0.00 | 0.04 | 0.05 | 0 | 0 |
| c256 | policies_c256_o10 | 5 | False | - | - | - | - | - | 0.28 | 0.75 | 0.52 | 0.00 | 1.00 | 0.00 | 0.03 | 0.04 | 0 | 0 |
| c1024 | policies_c1024_o10 | 5 | False | - | - | - | - | - | 0.20 | 0.68 | 0.46 | 0.00 | 1.00 | 0.00 | 0.03 | 0.05 | 0 | 0 |
| o0 | policies_c512_o0 | 5 | False | - | - | - | - | - | 0.20 | 0.62 | 0.41 | 0.00 | 1.00 | 0.00 | 0.04 | 0.05 | 0 | 0 |
| o20 | policies_c512_o20 | 5 | False | - | - | - | - | - | 0.22 | 0.70 | 0.44 | 0.00 | 1.00 | 0.00 | 0.04 | 0.05 | 0 | 0 |
| k3 | policies_c512_o10 | 3 | False | - | - | - | - | - | 0.23 | 0.57 | 0.40 | 0.00 | 1.00 | 0.00 | 0.04 | 0.05 | 0 | 0 |
| k10 | policies_c512_o10 | 10 | False | - | - | - | - | - | 0.16 | 0.75 | 0.44 | 0.00 | 1.00 | 0.00 | 0.04 | 0.05 | 0 | 0 |
| rerank | policies_c512_o10 | 5 | True | - | - | - | - | - | 0.00 | 0.00 | 0.00 | - | - | - | 0.00 | 0.00 | 0 | 0 |

Retrieval-only sweep (no LLM): all 40 answerable questions per config. Abstention = top similarity below the gateway threshold. Latency = retrieval (+ rerank) only. Ragas scores are from the baseline run (results/eval/baseline).
