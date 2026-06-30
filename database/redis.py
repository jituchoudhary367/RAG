"""
Redis client — async singleton for caching, sessions, and pub/sub.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import redis.asyncio as aioredis
from redis.asyncio import Redis

from config.settings import get_settings

settings = get_settings()


@lru_cache(maxsize=1)
def get_redis_client() -> Redis:
    """Return a cached async Redis client instance."""
    return aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        max_connections=50,
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
    )


async def redis_get(key: str) -> str | None:
    """Get a value from Redis by key."""
    client = get_redis_client()
    return await client.get(key)


async def redis_set(key: str, value: str, ttl: int | None = None) -> None:
    """Set a value in Redis with optional TTL (seconds)."""
    client = get_redis_client()
    if ttl:
        await client.setex(key, ttl, value)
    else:
        await client.set(key, value)


async def redis_delete(key: str) -> int:
    """Delete a key from Redis. Returns number of deleted keys."""
    client = get_redis_client()
    return await client.delete(key)


async def redis_exists(key: str) -> bool:
    """Check if a key exists in Redis."""
    client = get_redis_client()
    return bool(await client.exists(key))


async def redis_health_check() -> bool:
    """Ping Redis to confirm connectivity."""
    try:
        client = get_redis_client()
        return await client.ping()
    except Exception:
        return False


async def close_redis() -> None:
    """Close the Redis connection pool."""
    client = get_redis_client()
    # pyrefly: ignore [missing-attribute]
    await client.aclose()
