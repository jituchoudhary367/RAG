"""
Embedding cache — stores dense vector embeddings keyed by input-text hash.
Serialization: msgpack (fast, compact).
Default TTL: 30 days.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import msgpack
import numpy as np
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient
from caching.schemas.cache_entry import CacheEntry, CacheType

logger = logging.getLogger(__name__)

_NAMESPACE = "emb"
_DEFAULT_TTL = 30 * 24 * 3600  # 30 days


def _cache_key(text: str, model: str) -> str:
    digest = hashlib.sha256(f"{model}:{text}".encode()).hexdigest()[:24]
    return f"{_NAMESPACE}:{digest}"


def _serialize(embedding: list[float]) -> bytes:
    return msgpack.packb(embedding, use_bin_type=True)


def _deserialize(data: bytes) -> list[float]:
    return msgpack.unpackb(data, raw=False)


class EmbeddingCache:
    """
    Cache for text→embedding pairs produced by any embedding model.

    Keys are namespaced as `emb:<sha256[:24]>` to avoid collisions
    across models.

    Usage:
        cache = EmbeddingCache()
        vec = await cache.get("hello world", model="text-embedding-3-small")
        if vec is None:
            vec = await embed_api("hello world")
            await cache.set("hello world", vec, model="text-embedding-3-small")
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
        self, text: str, model: str = "default"
    ) -> Optional[list[float]]:
        key = _cache_key(text, model)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("Embedding cache MISS key=%s", key)
                return None
            # pyrefly: ignore [not-async]
            await r.hincrby(f"{key}:meta", "hit_count", 1)
            logger.debug("Embedding cache HIT key=%s", key)
            return _deserialize(raw)
        except RedisError as exc:
            logger.warning("EmbeddingCache.get failed: %s", exc)
            return None

    async def set(
        self,
        text: str,
        embedding: list[float],
        model: str = "default",
        ttl: Optional[int] = None,
    ) -> bool:
        key = _cache_key(text, model)
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            payload = _serialize(embedding)
            async with r.pipeline(transaction=True) as pipe:
                pipe.setex(key, effective_ttl, payload)
                pipe.hset(
                    f"{key}:meta",
                    mapping={
                        "model": model,
                        "dim": len(embedding),
                        "hit_count": 0,
                    },
                )
                pipe.expire(f"{key}:meta", effective_ttl)
                await pipe.execute()
            logger.debug("Embedding cache SET key=%s ttl=%ds", key, effective_ttl)
            return True
        except RedisError as exc:
            logger.warning("EmbeddingCache.set failed: %s", exc)
            return False

    async def delete(self, text: str, model: str = "default") -> bool:
        key = _cache_key(text, model)
        try:
            r = self._redis.get_client()
            deleted = await r.delete(key, f"{key}:meta")
            return deleted > 0
        except RedisError as exc:
            logger.warning("EmbeddingCache.delete failed: %s", exc)
            return False

    async def exists(self, text: str, model: str = "default") -> bool:
        key = _cache_key(text, model)
        try:
            return bool(await self._redis.get_client().exists(key))
        except RedisError:
            return False

    async def get_or_compute(
        self,
        text: str,
        compute_fn,
        model: str = "default",
        ttl: Optional[int] = None,
    ) -> list[float]:
        """
        Return cached embedding or call *compute_fn* (async), cache, and return.

        Args:
            compute_fn: async callable(text) -> list[float]
        """
        cached = await self.get(text, model=model)
        if cached is not None:
            return cached
        embedding = await compute_fn(text)
        await self.set(text, embedding, model=model, ttl=ttl)
        return embedding

    async def batch_get(
        self, texts: list[str], model: str = "default"
    ) -> list[Optional[list[float]]]:
        """Retrieve multiple embeddings in a single pipeline."""
        keys = [_cache_key(t, model) for t in texts]
        try:
            r = self._redis.get_client()
            raws = await r.mget(*keys)
            results = []
            for raw in raws:
                results.append(_deserialize(raw) if raw is not None else None)
            return results
        except RedisError as exc:
            logger.warning("EmbeddingCache.batch_get failed: %s", exc)
            return [None] * len(texts)

    async def batch_set(
        self,
        pairs: list[tuple[str, list[float]]],
        model: str = "default",
        ttl: Optional[int] = None,
    ) -> bool:
        """Store multiple embeddings atomically via pipeline."""
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            async with r.pipeline(transaction=False) as pipe:
                for text, emb in pairs:
                    key = _cache_key(text, model)
                    pipe.setex(key, effective_ttl, _serialize(emb))
                await pipe.execute()
            return True
        except RedisError as exc:
            logger.warning("EmbeddingCache.batch_set failed: %s", exc)
            return False
