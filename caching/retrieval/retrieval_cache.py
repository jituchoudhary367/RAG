"""
Retrieval cache — caches full retrieval pipelines results (chunks + metadata)
returned by the RAG retriever, keyed on the normalised query string.

Default TTL: 24 hours.
Serialization: msgpack.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

import msgpack
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient
from caching.schemas.cache_entry import CacheType

logger = logging.getLogger(__name__)

_NAMESPACE = "ret"
_DEFAULT_TTL = 24 * 3600  # 24 hours


def _normalize_query(query: str) -> str:
    """Lower-case, strip, collapse whitespace."""
    return " ".join(query.lower().split())


def _cache_key(query: str, filters: Optional[dict] = None) -> str:
    norm = _normalize_query(query)
    filter_str = json.dumps(filters, sort_keys=True) if filters else ""
    digest = hashlib.sha256(f"{norm}:{filter_str}".encode()).hexdigest()[:24]
    return f"{_NAMESPACE}:{digest}"


def _serialize(payload: Any) -> bytes:
    return msgpack.packb(payload, use_bin_type=True)


def _deserialize(data: bytes) -> Any:
    return msgpack.unpackb(data, raw=False)


class RetrievalCache:
    """
    Cache layer for retrieval results.

    The cached value is the full retrieval payload — a list of chunk dicts
    each carrying `id`, `text`, `score`, and `metadata`.

    Supports per-query metadata (top_k, filters, retrieval strategy) stored
    in a companion Redis Hash for diagnostics.

    Usage:
        cache = RetrievalCache()

        async def retrieve(query: str) -> list[dict]:
            cached = await cache.get(query)
            if cached:
                return cached
            chunks = await retriever.retrieve(query)
            await cache.set(query, chunks, meta={"strategy": "hybrid"})
            return chunks
    """

    def __init__(
        self,
        ttl: int = _DEFAULT_TTL,
        redis: Optional[RedisClient] = None,
    ) -> None:
        self._ttl = ttl
        self._redis = redis or RedisClient()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get(
        self,
        query: str,
        filters: Optional[dict] = None,
    ) -> Optional[list[dict[str, Any]]]:
        key = _cache_key(query, filters)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("RetrievalCache MISS key=%s", key)
                return None
            # Track hit count
            await r.hincrby(f"{key}:meta", "hit_count", 1)
            logger.debug("RetrievalCache HIT key=%s", key)
            return _deserialize(raw)
        except RedisError as exc:
            logger.warning("RetrievalCache.get failed: %s", exc)
            return None

    async def set(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        filters: Optional[dict] = None,
        ttl: Optional[int] = None,
        meta: Optional[dict] = None,
    ) -> bool:
        key = _cache_key(query, filters)
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            payload = _serialize(chunks)
            async with r.pipeline(transaction=True) as pipe:
                pipe.setex(key, effective_ttl, payload)
                pipe.hset(
                    f"{key}:meta",
                    mapping={
                        "query": _normalize_query(query),
                        "chunk_count": len(chunks),
                        "hit_count": 0,
                        **(meta or {}),
                    },
                )
                pipe.expire(f"{key}:meta", effective_ttl)
                await pipe.execute()
            logger.debug(
                "RetrievalCache SET key=%s chunks=%d ttl=%ds",
                key,
                len(chunks),
                effective_ttl,
            )
            return True
        except RedisError as exc:
            logger.warning("RetrievalCache.set failed: %s", exc)
            return False

    async def delete(
        self,
        query: str,
        filters: Optional[dict] = None,
    ) -> bool:
        key = _cache_key(query, filters)
        try:
            deleted = await self._redis.get_client().delete(key, f"{key}:meta")
            return deleted > 0
        except RedisError as exc:
            logger.warning("RetrievalCache.delete failed: %s", exc)
            return False

    async def get_or_retrieve(
        self,
        query: str,
        retrieve_fn,
        filters: Optional[dict] = None,
        ttl: Optional[int] = None,
        meta: Optional[dict] = None,
    ) -> list[dict[str, Any]]:
        """
        Return cached chunks or execute *retrieve_fn* (async) and cache.

        Args:
            retrieve_fn: async callable(query, filters) -> list[dict]
        """
        cached = await self.get(query, filters=filters)
        if cached is not None:
            return cached
        chunks = await retrieve_fn(query, filters)
        await self.set(query, chunks, filters=filters, ttl=ttl, meta=meta)
        return chunks
