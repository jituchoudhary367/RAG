"""
Vector cache — caches Approximate Nearest Neighbour (ANN) query results
so identical vector searches avoid hitting the vector store on every request.

Key: sha256(model + str(query_vector[:8] rounded to 5dp))[:24]
Serialization: msgpack
Default TTL: 24 hours (results change as the index grows; shorter than embeddings)
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Optional

import msgpack
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient

logger = logging.getLogger(__name__)

_NAMESPACE = "vec"
_DEFAULT_TTL = 24 * 3600  # 24 hours


def _vector_fingerprint(vector: list[float], model: str, top_k: int) -> str:
    """
    Produce a stable, compact fingerprint for a query vector.
    We round to 5 d.p. and use only the first 16 dims to keep the key short
    while still capturing vector identity for most practical use-cases.
    """
    sample = [round(v, 5) for v in vector[:16]]
    raw = f"{model}:{top_k}:{sample}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _cache_key(vector: list[float], model: str, top_k: int) -> str:
    return f"{_NAMESPACE}:{_vector_fingerprint(vector, model, top_k)}"


def _serialize(results: list[dict[str, Any]]) -> bytes:
    return msgpack.packb(results, use_bin_type=True)


def _deserialize(data: bytes) -> list[dict[str, Any]]:
    return msgpack.unpackb(data, raw=False)


class VectorCache:
    """
    Cache for vector-search result sets.

    Each cached entry stores the ranked list of document chunks returned
    by the vector store (id, score, metadata) so the same ANN query is
    only executed once per TTL window.

    Usage:
        cache = VectorCache()
        query_vec = [0.12, 0.34, ...]
        results = await cache.get(query_vec, model="ada-002", top_k=5)
        if results is None:
            results = await vector_store.search(query_vec, top_k=5)
            await cache.set(query_vec, results, model="ada-002", top_k=5)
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
        vector: list[float],
        model: str = "default",
        top_k: int = 5,
    ) -> Optional[list[dict[str, Any]]]:
        key = _cache_key(vector, model, top_k)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("VectorCache MISS key=%s", key)
                return None
            logger.debug("VectorCache HIT key=%s", key)
            return _deserialize(raw)
        except RedisError as exc:
            logger.warning("VectorCache.get failed: %s", exc)
            return None

    async def set(
        self,
        vector: list[float],
        results: list[dict[str, Any]],
        model: str = "default",
        top_k: int = 5,
        ttl: Optional[int] = None,
    ) -> bool:
        key = _cache_key(vector, model, top_k)
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            await r.setex(key, effective_ttl, _serialize(results))
            logger.debug("VectorCache SET key=%s ttl=%ds results=%d", key, effective_ttl, len(results))
            return True
        except RedisError as exc:
            logger.warning("VectorCache.set failed: %s", exc)
            return False

    async def delete(
        self,
        vector: list[float],
        model: str = "default",
        top_k: int = 5,
    ) -> bool:
        key = _cache_key(vector, model, top_k)
        try:
            deleted = await self._redis.get_client().delete(key)
            return deleted > 0
        except RedisError as exc:
            logger.warning("VectorCache.delete failed: %s", exc)
            return False

    async def get_or_search(
        self,
        vector: list[float],
        search_fn,
        model: str = "default",
        top_k: int = 5,
        ttl: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Return cached ANN results or execute *search_fn* and cache the outcome.

        Args:
            search_fn: async callable(vector, top_k) -> list[dict]
        """
        cached = await self.get(vector, model=model, top_k=top_k)
        if cached is not None:
            return cached
        results = await search_fn(vector, top_k)
        await self.set(vector, results, model=model, top_k=top_k, ttl=ttl)
        return results
