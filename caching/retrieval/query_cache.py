"""
Query cache — lightweight deduplication layer that maps a raw user query
to a canonical (normalised) form and caches the canonical key's result.

This sits *before* the retrieval cache in the pipeline and allows
semantically identical queries (different casing, extra whitespace,
minor rephrasing) to share a single cached retrieval result.

Default TTL: 24 hours.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import msgpack
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient

logger = logging.getLogger(__name__)

_NAMESPACE = "qry"
_DEFAULT_TTL = 24 * 3600  # 24 hours


def _normalize(query: str) -> str:
    return " ".join(query.strip().lower().split())


def _cache_key(query: str) -> str:
    digest = hashlib.sha256(_normalize(query).encode()).hexdigest()[:24]
    return f"{_NAMESPACE}:{digest}"


class QueryCache:
    """
    Thin cache that stores arbitrary JSON-serialisable query results
    indexed by normalised query text.

    Typical use: cache the *pointer* (retrieval cache key) or the full
    response for a given query so that the same question phrased differently
    hits the cache rather than the embedding + retrieval stack.

    Usage:
        qcache = QueryCache()

        result = await qcache.get("What is RAG?")
        if result is None:
            result = await full_rag_pipeline("What is RAG?")
            await qcache.set("What is RAG?", result)
    """

    def __init__(
        self,
        ttl: int = _DEFAULT_TTL,
        redis: Optional[RedisClient] = None,
    ) -> None:
        self._ttl = ttl
        self._redis = redis or RedisClient()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    async def get(self, query: str) -> Optional[dict]:
        key = _cache_key(query)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("QueryCache MISS key=%s", key)
                return None
            await r.hincrby(f"{key}:meta", "hit_count", 1)
            logger.debug("QueryCache HIT key=%s", key)
            return msgpack.unpackb(raw, raw=False)
        except RedisError as exc:
            logger.warning("QueryCache.get failed: %s", exc)
            return None

    async def set(
        self,
        query: str,
        value: dict,
        ttl: Optional[int] = None,
    ) -> bool:
        key = _cache_key(query)
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            payload = msgpack.packb(value, use_bin_type=True)
            async with r.pipeline(transaction=True) as pipe:
                pipe.setex(key, effective_ttl, payload)
                pipe.hset(
                    f"{key}:meta",
                    mapping={"normalized": _normalize(query), "hit_count": 0},
                )
                pipe.expire(f"{key}:meta", effective_ttl)
                await pipe.execute()
            logger.debug("QueryCache SET key=%s ttl=%ds", key, effective_ttl)
            return True
        except RedisError as exc:
            logger.warning("QueryCache.set failed: %s", exc)
            return False

    async def delete(self, query: str) -> bool:
        key = _cache_key(query)
        try:
            deleted = await self._redis.get_client().delete(key, f"{key}:meta")
            return deleted > 0
        except RedisError as exc:
            logger.warning("QueryCache.delete failed: %s", exc)
            return False

    async def exists(self, query: str) -> bool:
        try:
            return bool(await self._redis.get_client().exists(_cache_key(query)))
        except RedisError:
            return False

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def normalize(self, query: str) -> str:
        """Expose the normalisation function for upstream callers."""
        return _normalize(query)

    async def get_or_compute(
        self,
        query: str,
        compute_fn,
        ttl: Optional[int] = None,
    ) -> dict:
        """
        Return cached value or call *compute_fn*(query) -> dict, cache, return.
        """
        cached = await self.get(query)
        if cached is not None:
            return cached
        result = await compute_fn(query)
        await self.set(query, result, ttl=ttl)
        return result
