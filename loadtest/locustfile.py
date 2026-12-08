"""Locust workload for the RAG API.

Each simulated user repeatedly asks a random answerable question from the
evaluation set. Caching is disabled per request (use_cache=false) so the
measurements reflect the full pipeline, unless LOAD_USE_CACHE=true.

  locust -f loadtest/locustfile.py --host http://localhost:8080
"""
import json
import os
import pathlib
import random

from locust import HttpUser, between, task

QS = [json.loads(l)["question"] for l in open(pathlib.Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl")
      if json.loads(l)["answerable"]]
USE_CACHE = os.getenv("LOAD_USE_CACHE", "false").lower() == "true"


class RagUser(HttpUser):
    wait_time = between(float(os.getenv("LOAD_WAIT_MIN", "0.5")), float(os.getenv("LOAD_WAIT_MAX", "1.5")))

    @task
    def query(self):
        with self.client.post("/query", json={"question": random.choice(QS), "use_cache": USE_CACHE},
                              name="/query", catch_response=True, timeout=90) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
