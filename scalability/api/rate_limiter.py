"""
api/rate_limiter.py

Token-bucket rate limiter implemented as a FastAPI middleware.
Supports per-IP and per-API-key limiting backed by an in-process
store (swap Redis backend for multi-instance deployments).
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from threading import Lock
from typing import Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from scalability.schemas.cluster_config import RateLimiterConfig

logger = logging.getLogger(__name__)

_HEADER_API_KEY = "X-API-Key"
_HEADER_RETRY_AFTER = "Retry-After"
_HEADER_REMAINING = "X-RateLimit-Remaining"
_HEADER_LIMIT = "X-RateLimit-Limit"


class _TokenBucket:
    """Thread-safe token bucket."""

    __slots__ = ("capacity", "refill_rate", "_tokens", "_last_refill", "_lock")

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate   # tokens per second
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()
        self._lock = Lock()

    def consume(self, tokens: int = 1) -> tuple[bool, float, int]:
        """
        Attempt to consume *tokens* from the bucket.

        Returns:
            (allowed, retry_after_seconds, remaining_tokens)
        """
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(
                self.capacity,
                self._tokens + elapsed * self.refill_rate,
            )
            self._last_refill = now

            remaining = max(0, int(self._tokens) - tokens)
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True, 0.0, remaining
            else:
                deficit = tokens - self._tokens
                retry_after = deficit / self.refill_rate
                return False, retry_after, 0


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware implementing per-IP and per-API-key token-bucket
    rate limiting.

    Configuration
    -------------
    * ``requests_per_minute``: Sustained request rate (bucket refill rate).
    * ``burst_size``: Maximum bucket depth (allows short traffic bursts).
    * ``per_ip``: Enable per-IP limiting.
    * ``per_api_key``: Enable per-API-key limiting (key from ``X-API-Key``).

    Response headers
    ----------------
    ``X-RateLimit-Limit``, ``X-RateLimit-Remaining``, ``Retry-After``

    Args:
        app:    The ASGI application.
        config: Rate limiter configuration.
    """

    def __init__(self, app: ASGIApp, config: RateLimiterConfig) -> None:
        super().__init__(app)
        self.config = config
        self._refill_rate = config.requests_per_minute / 60.0
        self._ip_buckets: dict[str, _TokenBucket] = defaultdict(
            lambda: _TokenBucket(
                capacity=config.burst_size, refill_rate=self._refill_rate
            )
        )
        self._key_buckets: dict[str, _TokenBucket] = defaultdict(
            lambda: _TokenBucket(
                capacity=config.burst_size, refill_rate=self._refill_rate
            )
        )

    async def dispatch(self, request: Request, call_next) -> Response:
        client_ip = self._extract_ip(request)
        api_key = request.headers.get(_HEADER_API_KEY)

        # Exempt health-check endpoints from rate limiting
        if request.url.path in ("/health", "/readyz", "/livez"):
            return await call_next(request)

        allowed, retry_after, remaining = True, 0.0, self.config.burst_size

        if self.config.per_ip and client_ip:
            allowed, retry_after, remaining = self._ip_buckets[client_ip].consume()

        if allowed and self.config.per_api_key and api_key:
            allowed, retry_after, remaining = self._key_buckets[api_key].consume()

        if not allowed:
            logger.warning(
                "Rate limit exceeded | ip=%s api_key=%s retry_after=%.1fs",
                client_ip, api_key, retry_after,
            )
            return Response(
                content='{"detail": "Rate limit exceeded"}',
                status_code=429,
                media_type="application/json",
                headers={
                    _HEADER_RETRY_AFTER: str(int(retry_after) + 1),
                    _HEADER_LIMIT: str(self.config.requests_per_minute),
                    _HEADER_REMAINING: "0",
                },
            )

        response = await call_next(request)
        response.headers[_HEADER_LIMIT] = str(self.config.requests_per_minute)
        response.headers[_HEADER_REMAINING] = str(remaining)
        return response

    @staticmethod
    def _extract_ip(request: Request) -> Optional[str]:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        if request.client:
            return request.client.host
        return None
