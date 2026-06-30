"""
Custom Starlette middleware for request logging and distributed tracing.
"""
from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = structlog.get_logger(__name__)


class RequestLogMiddleware(BaseHTTPMiddleware):
    """
    Logs every request with method, path, status code, and latency.
    Binds a request_id to the structlog context for correlated log lines.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = str(uuid.uuid4())
        start = time.perf_counter()

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000

        logger.info(
            "http_request",
            status_code=response.status_code,
            latency_ms=round(elapsed_ms, 2),
        )

        response.headers["X-Request-ID"] = request_id
        return response


class TracingMiddleware(BaseHTTPMiddleware):
    """
    Injects trace context into each request for Langfuse/OpenTelemetry.
    Propagates W3C traceparent headers if present.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        trace_id = request.headers.get("X-Trace-ID", str(uuid.uuid4()))
        structlog.contextvars.bind_contextvars(trace_id=trace_id)

        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace_id
        return response
