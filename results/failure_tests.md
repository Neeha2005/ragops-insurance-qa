# Reliability and fault-tolerance test results

Run at 2026-12-09 16:49:33

| Scenario | Expected behaviour | Result | Evidence |
|---|---|---|---|
| Embedding replica fails (simulated LLM) | Route requests to available replicas | PASS | killed 1 of 2 embedding replicas; 30/30 queries succeeded, codes={'200': 30}, p95=4357 ms |
| Qdrant node fails (simulated LLM) | Continue retrieval where replication permits | PASS | stopped qdrant3 (3 shards x RF 2); 30/30 queries succeeded (baseline 10/10), p95=926 ms |
| LLM API unavailable | Bounded retries and graceful error response | PASS | HTTP 503 in 2583 ms, Retry-After=5, body={"error": "answer generation temporarily unavailable (LLM API error), please retry", "request_id": "15fbc3644d9195580d5a76eb3c375525"}, retry log lines=2 |
| Invalid document uploaded | Log failure without crashing ingestion | PASS | corrupt.pdf: failed (invalid document: cannot open PDF: Failed to open file '/dat); empty.txt: failed (invalid document: empty text file); malware.exe: failed (invalid document: unsupported file type: .exe); next valid doc -> indexed |
| Duplicate document uploaded | Prevent duplicate indexing | PASS | first upload: duplicate; second upload: duplicate ({"status": "duplicate", "reason": "already indexed (17 chunks)", "doc_hash": "ae80d89e9b74) |
| High concurrent load (simulated LLM) | Load balancing or controlled backpressure | PASS | 300 requests from 150 concurrent clients: codes={'200': 300} (503 = shed with Retry-After: 0), p95=7243 ms, service healthy afterwards=True |
| Relevant context unavailable | Abstain rather than generate unsupported answers | PASS | 'Does travel insurance cover damage ' -> abstained=True (LLM judged the retrieved context insufficient); 'What is the price of Bitcoin today?' -> abstained=True (no sufficiently relevant context retrieved); 'Who won the 2022 FIFA World Cup?' -> abstained=True (no sufficiently relevant context retrieved) |
