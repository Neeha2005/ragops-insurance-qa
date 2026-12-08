# Reliability and fault-tolerance test results

Run at 2026-12-08 17:10:57

| Scenario | Expected behaviour | Result | Evidence |
|---|---|---|---|
| Embedding replica fails | Route requests to available replicas | PASS | killed 1 of 2 embedding replicas; 30/30 queries succeeded, codes={'200': 30}, p95=2333 ms |
| Qdrant node fails | Continue retrieval where replication permits | PASS | stopped qdrant3 (3 shards x RF 2); 30/30 queries succeeded (baseline 10/10), p95=128 ms |
| LLM API unavailable | Bounded retries and graceful error response | PASS | HTTP 503 in 1749 ms, Retry-After=5, body={"error": "answer generation temporarily unavailable (LLM API error), please retry", "request_id": "14f3bed1cf89c65bd82b9234f2738ffc"}, retry log lines=2 |
| Invalid document uploaded | Log failure without crashing ingestion | PASS | corrupt.pdf: failed (invalid document: cannot open PDF: Failed to open file '/dat); empty.txt: failed (invalid document: empty text file); malware.exe: failed (invalid document: unsupported file type: .exe); next valid doc -> indexed |
| Duplicate document uploaded | Prevent duplicate indexing | PASS | first upload: indexed; second upload: duplicate ({"status": "duplicate", "reason": "already indexed (1 chunks)", "doc_hash": "66683f073129c) |
| High concurrent load | Load balancing or controlled backpressure | PASS | 300 requests from 150 concurrent clients: codes={'200': 300} (503 = shed with Retry-After: 0), p95=525 ms, service healthy afterwards=True |
| Relevant context unavailable | Abstain rather than generate unsupported answers | PASS | 'Does travel insurance cover damage ' -> abstained=True (no sufficiently relevant context retrieved); 'What is the price of Bitcoin today?' -> abstained=True (no sufficiently relevant context retrieved); 'Who won the 2022 FIFA World Cup?' -> abstained=True (no sufficiently relevant context retrieved) |
