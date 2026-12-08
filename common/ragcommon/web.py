"""FastAPI helpers: request-id middleware, metrics middleware, /metrics and
health endpoints, plus a bounded-retry async HTTP client."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from .logging import request_id_var
from .metrics import ERRORS, HTTP_LATENCY, HTTP_REQUESTS, INFLIGHT

log = logging.getLogger("ragcommon.web")
REQUEST_ID_HEADER = "X-Request-ID"


def instrument(app: FastAPI, service: str) -> None:
    """Add request-id propagation, latency/throughput metrics and a structured
    access log line to every request."""

    @app.middleware("http")
    async def _mw(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        token = request_id_var.set(rid)
        skip = request.url.path in ("/metrics", "/health", "/ready")
        start = time.perf_counter()
        if not skip:
            INFLIGHT.labels(service).inc()
        status = 500
        try:
            response: Response = await call_next(request)
            status = response.status_code
            response.headers[REQUEST_ID_HEADER] = rid
            return response
        except Exception:
            ERRORS.labels(service, "unhandled").inc()
            log.exception("unhandled error")
            raise
        finally:
            elapsed = time.perf_counter() - start
            if not skip:
                INFLIGHT.labels(service).dec()
                route = request.scope.get("route")
                endpoint = route.path if route is not None else request.url.path
                HTTP_REQUESTS.labels(service, endpoint, request.method, str(status)).inc()
                HTTP_LATENCY.labels(service, endpoint).observe(elapsed)
                log.info(
                    "request",
                    extra={
                        "method": request.method,
                        "path": request.url.path,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 2),
                    },
                )
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.PoolTimeout)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 502, 503, 504)
    return False


class ServiceClient:
    """Async HTTP client for service-to-service calls with timeouts and
    bounded, jittered exponential retries. Propagates X-Request-ID."""

    def __init__(self, base_url: str, timeout: float = 10.0, attempts: int = 3) -> None:
        self.base_url = base_url.rstrip("/")
        self.attempts = attempts
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=2.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {REQUEST_ID_HEADER: request_id_var.get()}
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.attempts),
            wait=wait_exponential_jitter(initial=0.2, max=2.0),
            retry=retry_if_exception(_retryable),
            reraise=True,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    log.warning("retrying call", extra={"target": self.base_url + path, "attempt": attempt.retry_state.attempt_number})
                r = await self._client.post(path, json=payload, headers=headers)
                r.raise_for_status()
                return r.json()
        raise RuntimeError("unreachable")

    async def get_ok(self, path: str) -> bool:
        try:
            r = await self._client.get(path, timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
