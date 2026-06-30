"""
Connection manager with retry/backoff, circuit breaker, and lifespan helpers for FastAPI.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Callable, Optional

from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient, RedisConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------


class CircuitState(str, Enum):
    CLOSED = "closed"      # normal — requests flow through
    OPEN = "open"          # tripped — requests rejected immediately
    HALF_OPEN = "half_open"  # probe — one request allowed to test recovery


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5      # consecutive failures to open
    recovery_timeout: float = 30.0  # seconds before entering HALF_OPEN
    success_threshold: int = 2      # successes in HALF_OPEN to close


class CircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig = CircuitBreakerConfig()) -> None:
        self._config = config
        self._state = CircuitState.CLOSED
        self._failure_count: int = 0
        self._success_count: int = 0
        self._opened_at: Optional[float] = None
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    async def call(self, coro_fn: Callable, *args, **kwargs):
        async with self._lock:
            if self._state == CircuitState.OPEN:
                elapsed = time.monotonic() - (self._opened_at or 0)
                if elapsed >= self._config.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._success_count = 0
                    logger.info("Circuit breaker → HALF_OPEN")
                else:
                    raise RedisError("Circuit breaker OPEN — request rejected")

        try:
            result = await coro_fn(*args, **kwargs)
            await self._on_success()
            return result
        except RedisError:
            await self._on_failure()
            raise

    async def _on_success(self) -> None:
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self._config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    logger.info("Circuit breaker → CLOSED")
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0

    async def _on_failure(self) -> None:
        async with self._lock:
            self._failure_count += 1
            if self._state in (CircuitState.CLOSED, CircuitState.HALF_OPEN):
                if self._failure_count >= self._config.failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()
                    logger.warning(
                        "Circuit breaker → OPEN after %d failures",
                        self._failure_count,
                    )


# ---------------------------------------------------------------------------
# Retry with exponential back-off
# ---------------------------------------------------------------------------


@dataclass
class RetryConfig:
    max_attempts: int = 3
    base_delay: float = 0.5   # seconds
    max_delay: float = 8.0
    exponential_base: float = 2.0
    jitter: bool = True


async def with_retry(coro_fn: Callable, *args, config: RetryConfig = RetryConfig(), **kwargs):
    """
    Execute *coro_fn* with exponential back-off retries.
    Raises the last exception when all attempts are exhausted.
    """
    import random

    last_exc: Exception = Exception("Unknown error")
    for attempt in range(1, config.max_attempts + 1):
        try:
            return await coro_fn(*args, **kwargs)
        except RedisError as exc:
            last_exc = exc
            if attempt == config.max_attempts:
                break
            delay = min(
                config.base_delay * (config.exponential_base ** (attempt - 1)),
                config.max_delay,
            )
            if config.jitter:
                delay *= random.uniform(0.8, 1.2)
            logger.warning(
                "Redis operation failed (attempt %d/%d), retrying in %.2fs: %s",
                attempt,
                config.max_attempts,
                delay,
                exc,
            )
            await asyncio.sleep(delay)

    logger.error("Redis operation failed after %d attempts", config.max_attempts)
    raise last_exc


# ---------------------------------------------------------------------------
# Connection Manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    """
    Owns the RedisClient lifecycle and exposes a circuit-breaker-guarded,
    retrying execute interface.

    Designed to be used as a singleton and wired into FastAPI lifespan.
    """

    def __init__(
        self,
        redis_config: Optional[RedisConfig] = None,
        circuit_config: Optional[CircuitBreakerConfig] = None,
        retry_config: Optional[RetryConfig] = None,
    ) -> None:
        self._redis_config = redis_config or RedisConfig()
        self._circuit = CircuitBreaker(circuit_config or CircuitBreakerConfig())
        self._retry = retry_config or RetryConfig()
        self._client = RedisClient()
        self._initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._initialized:
            return
        await self._client.initialize(self._redis_config)
        self._initialized = True
        logger.info("ConnectionManager started")

    async def stop(self) -> None:
        await self._client.close()
        self._initialized = False
        logger.info("ConnectionManager stopped")

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(self, coro_fn: Callable, *args, **kwargs):
        """
        Run a Redis coroutine with retry and circuit breaker protection.

        Example:
            r = manager.get_raw_client()
            value = await manager.execute(r.get, "my-key")
        """
        if not self._initialized:
            raise RuntimeError("ConnectionManager is not started")

        return await self._circuit.call(
            with_retry,
            coro_fn,
            *args,
            config=self._retry,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_raw_client(self):
        return self._client.get_client()

    async def health(self) -> dict:
        return await self._client.health_check()

    @property
    def circuit_state(self) -> CircuitState:
        return self._circuit.state


# ---------------------------------------------------------------------------
# FastAPI lifespan helper
# ---------------------------------------------------------------------------


@asynccontextmanager
async def redis_lifespan(manager: ConnectionManager) -> AsyncIterator[None]:
    """
    Async context manager for FastAPI lifespan events.

    Usage:
        from contextlib import asynccontextmanager
        from fastapi import FastAPI

        manager = ConnectionManager()

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            async with redis_lifespan(manager):
                yield

        app = FastAPI(lifespan=lifespan)
    """
    await manager.start()
    try:
        yield
    finally:
        await manager.stop()


# Module-level default manager
connection_manager = ConnectionManager()
