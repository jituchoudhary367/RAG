"""
Redis client singleton with connection pooling, health checks, and structured logging.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import redis.asyncio as aioredis
from redis.asyncio import Redis
from redis.asyncio.connection import ConnectionPool
from redis.exceptions import AuthenticationError, ConnectionError, RedisError, TimeoutError

logger = logging.getLogger(__name__)


class RedisConfig:
    host: str = os.getenv("REDIS_HOST", "localhost")
    port: int = int(os.getenv("REDIS_PORT", "6379"))
    db: int = int(os.getenv("REDIS_DB", "0"))
    password: Optional[str] = os.getenv("REDIS_PASSWORD")
    username: Optional[str] = os.getenv("REDIS_USERNAME")
    ssl: bool = os.getenv("REDIS_SSL", "false").lower() == "true"
    ssl_certfile: Optional[str] = os.getenv("REDIS_SSL_CERTFILE")
    ssl_keyfile: Optional[str] = os.getenv("REDIS_SSL_KEYFILE")
    ssl_ca_certs: Optional[str] = os.getenv("REDIS_SSL_CA_CERTS")

    # Pool settings
    max_connections: int = int(os.getenv("REDIS_MAX_CONNECTIONS", "50"))
    socket_timeout: float = float(os.getenv("REDIS_SOCKET_TIMEOUT", "5.0"))
    socket_connect_timeout: float = float(os.getenv("REDIS_CONNECT_TIMEOUT", "3.0"))
    socket_keepalive: bool = True
    retry_on_timeout: bool = True
    decode_responses: bool = False  # raw bytes for msgpack compatibility


class RedisClient:
    """
    Async Redis client wrapping aioredis with a shared ConnectionPool.

    Usage:
        client = RedisClient()
        await client.initialize()
        r = client.get_client()
        await r.set("key", b"value")
        await client.close()
    """

    _instance: Optional[RedisClient] = None
    _pool: Optional[ConnectionPool] = None
    _client: Optional[Redis] = None

    def __new__(cls) -> RedisClient:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self, config: Optional[RedisConfig] = None) -> None:
        """Create the connection pool and verify connectivity."""
        cfg = config or RedisConfig()

        pool_kwargs: dict = {
            "host": cfg.host,
            "port": cfg.port,
            "db": cfg.db,
            "max_connections": cfg.max_connections,
            "socket_timeout": cfg.socket_timeout,
            "socket_connect_timeout": cfg.socket_connect_timeout,
            "socket_keepalive": cfg.socket_keepalive,
            "retry_on_timeout": cfg.retry_on_timeout,
            "decode_responses": cfg.decode_responses,
        }

        if cfg.password:
            pool_kwargs["password"] = cfg.password
        if cfg.username:
            pool_kwargs["username"] = cfg.username
        if cfg.ssl:
            pool_kwargs.update(
                {
                    "ssl": True,
                    "ssl_certfile": cfg.ssl_certfile,
                    "ssl_keyfile": cfg.ssl_keyfile,
                    "ssl_ca_certs": cfg.ssl_ca_certs,
                }
            )

        self._pool = aioredis.ConnectionPool(**pool_kwargs)
        self._client = aioredis.Redis(connection_pool=self._pool)

        await self._verify_connection()
        logger.info(
            "Redis client initialized",
            extra={"host": cfg.host, "port": cfg.port, "db": cfg.db},
        )

    async def close(self) -> None:
        """Gracefully close all pooled connections."""
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._pool:
            await self._pool.aclose()
            self._pool = None
        logger.info("Redis connection pool closed")

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_client(self) -> Redis:
        if self._client is None:
            raise RuntimeError(
                "RedisClient is not initialized. Call `await RedisClient().initialize()` first."
            )
        return self._client

    # ------------------------------------------------------------------
    # Health / diagnostics
    # ------------------------------------------------------------------

    async def ping(self) -> bool:
        """Return True if Redis responds to PING."""
        try:
            return await self._client.ping()
        except RedisError:
            return False

    async def health_check(self) -> dict:
        """Return a structured health snapshot."""
        try:
            latency_ms = await self._measure_latency()
            info = await self._client.info("server")
            pool_info = self._pool_stats()
            return {
                "status": "healthy",
                "latency_ms": latency_ms,
                "redis_version": info.get("redis_version"),
                "used_memory_human": info.get("used_memory_human"),
                "connected_clients": info.get("connected_clients"),
                **pool_info,
            }
        except RedisError as exc:
            logger.error("Redis health check failed: %s", exc)
            return {"status": "unhealthy", "error": str(exc)}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _verify_connection(self) -> None:
        try:
            await self._client.ping()
        except AuthenticationError as exc:
            raise RuntimeError("Redis authentication failed.") from exc
        except (ConnectionError, TimeoutError) as exc:
            raise RuntimeError(f"Cannot reach Redis: {exc}") from exc

    async def _measure_latency(self) -> float:
        import time

        start = time.perf_counter()
        await self._client.ping()
        return round((time.perf_counter() - start) * 1000, 3)

    def _pool_stats(self) -> dict:
        if self._pool is None:
            return {}
        return {
            "pool_max_connections": self._pool.max_connections,
            "pool_created_connections": len(self._pool._created_connections),
            "pool_available_connections": len(self._pool._available_connections),
        }


# Module-level singleton
redis_client = RedisClient()
