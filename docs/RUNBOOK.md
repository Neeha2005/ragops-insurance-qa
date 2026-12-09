# Step-by-step runbook (Windows + Docker Desktop)

Commands work in **Command Prompt** and PowerShell (in PowerShell, type `curl.exe` instead of `curl`).

| # | Step | Time |
|---|---|---|
| 0 | Prerequisites | 5 min |
| 1 | Clone and configure | 2 min |
| 2 | Build and start | 10–20 min (first time) |
| 3 | Wait for indexing | 2–5 min |
| 4 | First query | 1 min |
| 5 | Grafana and live URL | 2 min |
| 6 | Build the tools container | 5 min |
| 7 | Verify the 50 reference answers | 30–60 min (manual) |
| 8 | Baseline evaluation | 15–40 min |
| 9 | Experiments | 2–6 h (can be split) |
| 10 | Load tests | ~40 min |
| 11 | Failure tests | ~5 min |
| 12 | Report and push | 1–2 h |


## Short on time? The fastest full path (Command Prompt)
None of steps 2–4 use Groq tokens, so you can run them right away. Run them one after another, in the same window.
1. Window 2: Ragas on the baseline (leave it running; rerun it later to add more scores; report whatever coverage you have):
   `docker compose run --rm tools python eval/run_eval.py --name baseline --judge-models openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b`
2. Parameter experiments with no LLM (chunk size, overlap, top-k, reranking; all 40 answerable questions), about 30–60 min, mostly indexing:
   `docker compose run --rm tools python eval/experiments.py --retrieval-only`
3. Load tests with the simulated LLM (1/2/4 replicas x 1–100 users), about 25–40 min:
   `docker compose run --rm tools python loadtest/run_matrix.py --mode mock` then `docker compose run --rm tools python loadtest/plot.py --mode mock`
4. Failure tests, about 5–15 min: `docker compose run --rm tools python scripts/failure_tests.py` (if the Groq quota is used up, rerun the infrastructure scenarios with `--only embedding,qdrant,load --mock`)
5. Live Grafana URL: `docker compose --profile public up -d tunnel`, then `docker compose logs tunnel | findstr trycloudflare`
6. Fill in docs\report.md from results\ (eval\baseline\summary.json, experiments.md, the load-test and failure-test files), then commit and push.

## 0. Prerequisites
- Docker Desktop is running. In *Settings → Resources*, give it at least **6 GB** of memory and 4 CPUs.
- Git. (Python is not needed: the scripts run in the tools container.)
- A Groq API key from https://console.groq.com/keys.

## 1. Clone and configure
```
cd $HOME\Documents
git clone https://github.com/Neeha2005/ragops-insurance-qa.git
cd ragops-insurance-qa
Copy-Item .env.example .env
notepad .env      # set GROQ_API_KEY=gsk_... and GRAFANA_ADMIN_PASSWORD=<something>
```

## 2. Build and start
```
docker compose up --build -d
docker compose ps
```
**Success:** every service shows `running`, most show `(healthy)`, and `ingest-bootstrap` shows `Exited (0)`.

## 3. Wait for indexing
```
Invoke-RestMethod http://localhost:8001/jobs | Format-Table doc_name, status
(Invoke-RestMethod http://localhost:6333/collections/policies).result.points_count
```
**Success:** all 5 PDFs show `indexed` and points_count is well above 0. The scanned Home PDF takes the longest (OCR).
If a download failed (`docker compose logs ingest-bootstrap`), run `docker compose up -d ingest-bootstrap` again.

## 4. First query
```
$body = @{ question = "Does motor insurance cover damage caused by flooding?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8080/query -ContentType "application/json" -Body $body
```
Or open http://localhost:8080/docs → `/query` → *Try it out*.
**Success:** `abstained: False`, an answer with `[1]` citations, and `sources` pointing to the Motor PDF.
Also ask "What is the price of Bitcoin today?". **Success:** `abstained: True`.

## 5. Grafana and live URL
- Open http://localhost:3000 and go to Dashboards → RAGOps → *RAGOps – Insurance QA Overview*. Panels fill in as you send queries.
- To get the live URL:
```
docker compose --profile public up -d tunnel
docker compose logs tunnel | Select-String trycloudflare
```
The URL changes every time the tunnel restarts, so start it shortly before you submit or demo.
- For logs, go to Explore → Loki → `{compose_service="gateway"} | json`.

## 6. Tools container (no local Python needed)
All evaluation, experiment, load-test and failure-test scripts run inside Docker, so your local Python version doesn't matter. Build the tools image once (about 150 MB extra to download):
```
docker compose --profile tools build tools
```
Then run any script with `docker compose run --rm tools python <script>`. Results are written straight into the `results\` folder of your repo.
(If you do want local Python: use Python 3.11 or 3.12. Python 3.14 has no wheels yet for some of the packages.)

## 7. Verify the reference answers
Open `eval\build_questions.py`. For each answerable question, check the answer against the PDF page listed. Fix any you disagree with, then run `docker compose run --rm tools python eval/build_questions.py` to regenerate `questions.jsonl`.

## 8. Baseline evaluation (full 50 questions, all 5 Ragas metrics)
```
docker compose run --rm tools python eval/run_eval.py --name baseline --workers 2
```
**Free-tier budget.** Groq gives each model 200K tokens/day. The generator (`openai/gpt-oss-20b`) and the two judges (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`) each have their own quota, and the script spreads the metrics over the judges. Judging the full baseline needs roughly 300K tokens per judge, so it takes **about 2 days** on the free tier. qwen also has a 1,000 output-tokens-per-minute limit, so it only judges the short-answer metrics (answer relevancy, context precision), one call at a time; the gpt-oss judges take faithfulness, context recall and answer correctness. Groq's daily limit is a rolling 24-hour window, so quota comes back gradually rather than at midnight.
**Resumable.** Answers and every finished (question, metric) score are saved after each batch of 8. Before each batch the judge is checked; when its daily quota is used up, that metric stops at once with Groq's "try again in ..." message and the others continue. Run **the same command** again later; it only scores what's missing. `summary.json` shows `coverage` per metric and `"complete": true` when everything is scored.
- Don't add gpt-oss-20b as a judge on days you run experiments, because the experiments need its quota to generate answers.
- Faster: once the baseline answers are saved, the generator quota is free that day, so you can add it as a third judge by appending `--judge-models openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b` to the command. This usually finishes the baseline in one day. Mention in the report that gpt-oss-20b judged some metrics on its own answers.
- Faithfulness and answer relevancy are scored on answered questions only; abstentions are reported as `false_abstention_answerable`.
- If many answerable questions abstain (`false_abstention_answerable` is high), lower `ABSTAIN_SCORE_THRESHOLD` in `.env` (e.g. 0.45), run `docker compose up -d gateway`, and re-run with `--fresh`.
- If `qwen/qwen3.8-27b` isn't available on your account, set `JUDGE_MODELS=openai/gpt-oss-120b` in `.env`.
- To see Groq's remaining quota per model: https://console.groq.com/settings/limits

## 9. Experiments (chunk size, overlap, top-k, reranking)
The sweep uses a stratified sample of 20 answerable questions (+4 negatives) and 4 Ragas metrics per config. LLM context precision is replaced by the free page-level precision@k. That is about 60–130K generator tokens and about 60K per judge per config, so plan **2–3 configs per day** (the generator quota is the bottleneck).
1. Index all collections and run the free retrieval/abstention metrics (no judge tokens):
```
docker compose run --rm tools python eval/experiments.py --no-ragas
```
2. Then add Ragas scores, a few configs per day. The assignment needs at least 3 parameters; chunk size, top-k and reranking are enough:
```
docker compose run --rm tools python eval/experiments.py --skip-index --only baseline,c256,c1024
docker compose run --rm tools python eval/experiments.py --skip-index --only k3,k10,rerank
docker compose run --rm tools python eval/experiments.py --skip-index --only o0,o20        # optional
```
Re-running a batch after a rate-limit error only fills in what's missing.
**Output:** `results\experiments.md`, `experiments_quality.png`, `experiments_latency.png` (built from `results\eval_sweep\`).

## 10. Load tests
```
docker compose run --rm tools python loadtest/run_matrix.py --mode mock      # ~25 min, simulated LLM
docker compose run --rm tools python loadtest/plot.py --mode mock
docker compose run --rm tools python loadtest/run_matrix.py --mode real --users 1,10,25 --duration 60s   # ~15 min, real Groq
docker compose run --rm tools python loadtest/plot.py --mode real
```
Close other heavy apps while these run. Real-LLM runs will show 429s and errors at higher user counts. That is expected: record it as the rate-limit finding.
Also record your Groq limits from https://console.groq.com/settings/limits.

## 11. Failure tests
```
docker compose run --rm tools python scripts/failure_tests.py
```
**Output:** `results\failure_tests.md`. If one scenario fails, re-run just that one with `--only qdrant` (or whichever failed).

## 12. Report and push
Paste the results into `docs\report.md` sections 5–7, then:
```
git add results docs eval
git commit -m "Add measured results and report"
git push
```

## Troubleshooting
- **Build fails with `pip install ... exit code: 1` or `THESE PACKAGES DO NOT MATCH THE HASHES`:** a download was cut off on a slow connection. Turn off any VPN, then build one image at a time: `$env:COMPOSE_PARALLEL_LIMIT=1; docker compose build`. Downloaded packages are cached between attempts, so each retry is faster. All Python services share one image, so packages download only once.
- **A container keeps restarting:** run `docker compose logs <service> --tail 50`.
- **cAdvisor fails on Docker Desktop:** only the CPU/memory Grafana panels are affected. The load-test script measures CPU and memory with `docker stats` instead.
- **Start over completely:** `docker compose down -v`, then `docker compose up --build -d`. This deletes all indexed data.
