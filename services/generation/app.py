"""Generation service: builds a grounded prompt from retrieved chunks and calls
an LLM API (Groq, OpenAI-compatible). Bounded retries, timeouts, token and
cost accounting, and an abstention protocol.

LLM_MODE=mock replaces the external API with a simulated endpoint (random
latency, fake tokens) so infrastructure load tests are not limited by the
provider's rate limits. Mock results are reported separately.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragcommon.logging import setup_logging
from ragcommon.metrics import ERRORS, LLM_CALLS, LLM_COST, LLM_RETRIES, LLM_TOKENS, STAGE_LATENCY
from ragcommon.web import instrument

SERVICE = "generation"
log = setup_logging(SERVICE)

LLM_MODE = os.getenv("LLM_MODE", "groq")  # groq | mock
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
# gpt-oss models are reasoning models: keep reasoning short so it does not eat the token budget
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
# USD per 1M tokens (input, output) used for the cost estimate. Defaults are
# Groq's list price for openai/gpt-oss-20b; check https://console.groq.com/docs/models
PRICE_IN = float(os.getenv("LLM_PRICE_INPUT_PER_M", "0.075"))
PRICE_OUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0.30"))
MOCK_LATENCY_MS = (int(os.getenv("MOCK_LATENCY_MIN_MS", "300")), int(os.getenv("MOCK_LATENCY_MAX_MS", "900")))
ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"


def _api_key() -> str:
    # Docker secret file takes precedence over the env var.
    path = os.getenv("LLM_API_KEY_FILE", "/run/secrets/groq_api_key")
    if os.path.exists(path):
        return open(path).read().strip()
    return os.getenv("GROQ_API_KEY", "")


SYSTEM_PROMPT = f"""You are an insurance policy assistant for UBL Insurers policy wordings.
Answer ONLY using the numbered context passages provided. Rules:
1. Every factual statement must be supported by the context; cite passages inline like [1], [2].
2. If the context does not contain enough information to answer, reply with exactly "{ABSTAIN_TOKEN}" and nothing else.
3. If the question is unrelated to insurance policies, reply with exactly "{ABSTAIN_TOKEN}".
4. Be concise and precise; mention conditions, limits and exclusions that apply.
5. Never invent amounts, limits or clauses."""

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["http"] = httpx.AsyncClient(timeout=httpx.Timeout(LLM_TIMEOUT, connect=3.0))
    key = _api_key()
    if LLM_MODE != "mock" and not key:
        log.warning("no LLM API key configured; generation calls will fail")
    log.info("generation ready", extra={"mode": LLM_MODE, "model": LLM_MODEL, "base_url": LLM_BASE_URL})
    yield
    await state["http"].aclose()


app = FastAPI(title="Generation Service", version="1.0", lifespan=lifespan)
instrument(app, SERVICE)


class ContextChunk(BaseModel):
    text: str
    doc_name: str = ""
    page: int | None = None
    section: str | None = None


class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    contexts: list[ContextChunk]
    model: str | None = None
    temperature: float = 0.0


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    cited: list[int]
    model: str
    usage: dict[str, int]
    cost_usd: float
    latency_ms: float
    attempts: int


def build_prompt(question: str, contexts: list[ContextChunk]) -> list[dict[str, str]]:
    blocks = []
    for i, c in enumerate(contexts, 1):
        loc = f"{c.doc_name}, page {c.page}" + (f", section: {c.section}" if c.section else "")
        blocks.append(f"[{i}] ({loc})\n{c.text}")
    ctx = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    user = f"Context passages:\n{ctx}\n\nQuestion: {question}\n\nAnswer (with [n] citations):"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class LLMUnavailable(Exception):
    pass


async def _call_groq(messages, model: str, temperature: float) -> tuple[str, dict[str, int], int]:
    """Call the OpenAI-compatible chat endpoint with bounded retries.

    Retries only transient failures (network errors, 429, 5xx) with exponential
    backoff (honouring Retry-After, capped at 8 s). Client errors fail fast.
    """
    headers = {"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": LLM_MAX_TOKENS}
    if "gpt-oss" in model and LLM_REASONING_EFFORT:
        payload["reasoning_effort"] = LLM_REASONING_EFFORT
        payload["include_reasoning"] = False
    err = "unknown"
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        delay = min(0.5 * 2 ** (attempt - 1), 8.0)
        try:
            r = await state["http"].post(f"{LLM_BASE_URL}/chat/completions", json=payload, headers=headers)
        except httpx.TransportError as e:
            err, retryable = type(e).__name__, True
        else:
            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage", {})
                LLM_CALLS.labels(model, "ok").inc()
                return (data["choices"][0]["message"].get("content") or "").strip(), {
                    "input_tokens": int(usage.get("prompt_tokens", 0)),
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                }, attempt
            err = f"HTTP {r.status_code}: {r.text[:300]}"  # provider error body (no secrets in it)
            retryable = r.status_code == 429 or r.status_code >= 500
            ra = r.headers.get("retry-after")
            if ra:
                try:
                    delay = min(float(ra), 8.0)
                except ValueError:
                    pass
        if not retryable or attempt == LLM_MAX_RETRIES:
            break
        LLM_RETRIES.labels(model).inc()
        log.warning("llm retry", extra={"attempt": attempt, "reason": err, "sleep_s": delay})
        await asyncio.sleep(delay + random.uniform(0, 0.2))
    LLM_CALLS.labels(model, "error").inc()
    raise LLMUnavailable(err)


async def _call_mock(messages, model: str) -> tuple[str, dict[str, int], int]:
    await asyncio.sleep(random.uniform(*MOCK_LATENCY_MS) / 1000)
    user = messages[-1]["content"]
    in_tokens = len(user) // 4 + len(SYSTEM_PROMPT) // 4
    if "(no context retrieved)" in user:
        text = ABSTAIN_TOKEN
    else:
        first = re.search(r"\[1\] \([^)]*\)\n(.{0,300})", user, re.S)
        text = f"(mock) Based on the policy: {first.group(1).strip() if first else ''} [1]"
    LLM_CALLS.labels(model, "ok").inc()
    return text, {"input_tokens": in_tokens, "output_tokens": len(text) // 4}, 1


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    model = "mock-llm" if LLM_MODE == "mock" else (req.model or LLM_MODEL)
    messages = build_prompt(req.question, req.contexts)
    t = time.perf_counter()
    try:
        if LLM_MODE == "mock":
            text, usage, attempts = await _call_mock(messages, model)
        else:
            text, usage, attempts = await _call_groq(messages, model, req.temperature)
    except LLMUnavailable as e:
        ERRORS.labels(SERVICE, "llm_unavailable").inc()
        log.error("llm api failure", extra={"model": model, "error": str(e), "retries": LLM_MAX_RETRIES})
        raise HTTPException(503, detail={"error": "llm_unavailable", "reason": str(e)}) from e
    elapsed = time.perf_counter() - t
    STAGE_LATENCY.labels("llm").observe(elapsed)
    LLM_TOKENS.labels(model, "input").inc(usage["input_tokens"])
    LLM_TOKENS.labels(model, "output").inc(usage["output_tokens"])
    cost = 0.0 if LLM_MODE == "mock" else (usage["input_tokens"] * PRICE_IN + usage["output_tokens"] * PRICE_OUT) / 1e6
    LLM_COST.labels(model).inc(cost)
    abstained = ABSTAIN_TOKEN in text
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(req.contexts)})
    log.info(
        "generated",
        extra={"model": model, "abstained": abstained, "usage": usage, "cost_usd": round(cost, 8), "llm_ms": round(elapsed * 1000, 1), "attempts": attempts},
    )
    return GenerateResponse(
        answer=text, abstained=abstained, cited=cited, model=model, usage=usage,
        cost_usd=cost, latency_ms=round(elapsed * 1000, 2), attempts=attempts,
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE, "mode": LLM_MODE, "model": LLM_MODEL, "replica": os.getenv("HOSTNAME")}
