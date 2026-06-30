"""
Citation cache — caches formatted citation objects associated with
a retrieval result or LLM response.  Citations are keyed on the
document/chunk identifiers so the same source referenced across
multiple queries is only formatted once.

Default TTL: 24 hours.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Optional

import msgpack
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient

logger = logging.getLogger(__name__)

_NAMESPACE = "cit"
_DEFAULT_TTL = 24 * 3600  # 24 hours


def _cache_key(doc_id: str, style: str = "apa") -> str:
    digest = hashlib.sha256(f"{style}:{doc_id}".encode()).hexdigest()[:24]
    return f"{_NAMESPACE}:{digest}"


def _serialize(value: Any) -> bytes:
    return msgpack.packb(value, use_bin_type=True)


def _deserialize(data: bytes) -> Any:
    return msgpack.unpackb(data, raw=False)


class CitationCache:
    """
    Cache for formatted citations.

    Each entry maps a (doc_id, citation_style) pair to a formatted citation
    dict:
        {
            "id": str,
            "title": str,
            "authors": list[str],
            "url": str,
            "formatted": str,   # e.g. APA string
            "style": str,
        }

    Usage:
        cache = CitationCache()
        citation = await cache.get("doc-abc123", style="apa")
        if citation is None:
            citation = format_citation(chunk_metadata, style="apa")
            await cache.set("doc-abc123", citation, style="apa")
    """

    def __init__(
        self,
        ttl: int = _DEFAULT_TTL,
        redis: Optional[RedisClient] = None,
    ) -> None:
        self._ttl = ttl
        self._redis = redis or RedisClient()

    # ------------------------------------------------------------------
    # Single-doc API
    # ------------------------------------------------------------------

    async def get(
        self,
        doc_id: str,
        style: str = "apa",
    ) -> Optional[dict[str, Any]]:
        key = _cache_key(doc_id, style)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("CitationCache MISS key=%s", key)
                return None
            logger.debug("CitationCache HIT key=%s", key)
            return _deserialize(raw)
        except RedisError as exc:
            logger.warning("CitationCache.get failed: %s", exc)
            return None

    async def set(
        self,
        doc_id: str,
        citation: dict[str, Any],
        style: str = "apa",
        ttl: Optional[int] = None,
    ) -> bool:
        key = _cache_key(doc_id, style)
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            await r.setex(key, effective_ttl, _serialize(citation))
            logger.debug("CitationCache SET key=%s ttl=%ds", key, effective_ttl)
            return True
        except RedisError as exc:
            logger.warning("CitationCache.set failed: %s", exc)
            return False

    async def delete(self, doc_id: str, style: str = "apa") -> bool:
        key = _cache_key(doc_id, style)
        try:
            return bool(await self._redis.get_client().delete(key))
        except RedisError as exc:
            logger.warning("CitationCache.delete failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Batch API
    # ------------------------------------------------------------------

    async def batch_get(
        self,
        doc_ids: list[str],
        style: str = "apa",
    ) -> list[Optional[dict[str, Any]]]:
        """Retrieve citations for multiple doc IDs in a single pipeline round-trip."""
        keys = [_cache_key(d, style) for d in doc_ids]
        try:
            r = self._redis.get_client()
            raws = await r.mget(*keys)
            return [_deserialize(raw) if raw is not None else None for raw in raws]
        except RedisError as exc:
            logger.warning("CitationCache.batch_get failed: %s", exc)
            return [None] * len(doc_ids)

    async def batch_set(
        self,
        entries: list[tuple[str, dict[str, Any]]],
        style: str = "apa",
        ttl: Optional[int] = None,
    ) -> bool:
        """Store multiple citations in a single pipeline."""
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            r = self._redis.get_client()
            async with r.pipeline(transaction=False) as pipe:
                for doc_id, citation in entries:
                    pipe.setex(_cache_key(doc_id, style), effective_ttl, _serialize(citation))
                await pipe.execute()
            return True
        except RedisError as exc:
            logger.warning("CitationCache.batch_set failed: %s", exc)
            return False

    async def get_or_format(
        self,
        doc_id: str,
        format_fn,
        style: str = "apa",
        ttl: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Return cached citation or call *format_fn*(doc_id, style) -> dict and cache.
        """
        cached = await self.get(doc_id, style=style)
        if cached is not None:
            return cached
        citation = await format_fn(doc_id, style)
        await self.set(doc_id, citation, style=style, ttl=ttl)
        return citation
