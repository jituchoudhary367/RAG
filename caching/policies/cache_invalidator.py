"""
Cache invalidator — provides targeted and bulk cache eviction strategies.

Strategies:
  1. Key invalidation   — delete specific key(s)
  2. Pattern eviction   — SCAN + DEL matching a glob pattern
  3. Tag-based eviction — entries tagged at write-time share a Redis Set;
                          invalidate the tag to delete all members
  4. Namespace flush    — evict an entire cache namespace (e.g. all embeddings)
  5. Model-based flush  — evict all entries produced by a given model version

WARNING: SCAN-based operations are O(n) over the keyspace.  Run them during
low-traffic windows or off-peak hours in production.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient
from caching.schemas.cache_entry import CacheType

logger = logging.getLogger(__name__)

# Namespace prefixes — must stay in sync with individual cache modules
_NAMESPACE_MAP: dict[CacheType, str] = {
    CacheType.EMBEDDING: "emb",
    CacheType.VECTOR: "vec",
    CacheType.RETRIEVAL: "ret",
    CacheType.QUERY: "qry",
    CacheType.LLM_RESPONSE: "llm",
    CacheType.CITATION: "cit",
}

_TAG_INDEX_PREFIX = "tag"  # e.g. tag:model:ada-002


class CacheInvalidator:
    """
    Targeted cache eviction utilities.

    All methods are safe to call even if the key/pattern does not exist.
    They return the number of keys deleted.

    Usage:
        inv = CacheInvalidator()

        # Single key
        await inv.delete_key("emb:abc123")

        # All embeddings for a given model
        await inv.flush_by_tag("model:ada-002")

        # Entire embedding namespace
        await inv.flush_namespace(CacheType.EMBEDDING)

        # Full wipe (nuclear option)
        await inv.flush_all()
    """

    def __init__(
        self,
        redis: Optional[RedisClient] = None,
        scan_count: int = 100,
    ) -> None:
        self._redis = redis or RedisClient()
        self._scan_count = scan_count

    # ------------------------------------------------------------------
    # Key-level operations
    # ------------------------------------------------------------------

    async def delete_key(self, *keys: str) -> int:
        """Delete one or more exact keys.  Returns number of keys removed."""
        if not keys:
            return 0
        try:
            deleted = await self._redis.get_client().delete(*keys)
            logger.info("Invalidated %d key(s): %s", deleted, keys)
            return deleted
        except RedisError as exc:
            logger.error("delete_key failed: %s", exc)
            return 0

    # ------------------------------------------------------------------
    # Pattern-based (SCAN + DEL)
    # ------------------------------------------------------------------

    async def flush_pattern(self, pattern: str) -> int:
        """
        Delete all keys matching *pattern* using SCAN to avoid blocking.
        Returns total keys deleted.
        """
        r = self._redis.get_client()
        total = 0
        cursor = 0
        try:
            while True:
                cursor, keys = await r.scan(
                    cursor, match=pattern, count=self._scan_count
                )
                if keys:
                    deleted = await r.delete(*keys)
                    total += deleted
                if cursor == 0:
                    break
        except RedisError as exc:
            logger.error("flush_pattern(%s) failed: %s", pattern, exc)
        logger.info("flush_pattern(%s) deleted %d keys", pattern, total)
        return total

    # ------------------------------------------------------------------
    # Namespace flush
    # ------------------------------------------------------------------

    async def flush_namespace(self, cache_type: CacheType) -> int:
        """Evict all keys belonging to a cache namespace."""
        prefix = _NAMESPACE_MAP.get(cache_type)
        if not prefix:
            raise ValueError(f"Unknown cache type: {cache_type}")
        return await self.flush_pattern(f"{prefix}:*")

    # ------------------------------------------------------------------
    # Tag-based eviction
    # ------------------------------------------------------------------

    async def register_tag(self, tag: str, key: str, ttl: int = 86400) -> None:
        """
        Associate *key* with *tag*.  Called at write-time by cache setters
        that opt into tag-based invalidation.

        The tag index is a Redis Set stored at `tag:<tag>`.
        """
        tag_key = f"{_TAG_INDEX_PREFIX}:{tag}"
        try:
            r = self._redis.get_client()
            async with r.pipeline(transaction=True) as pipe:
                pipe.sadd(tag_key, key)
                pipe.expire(tag_key, ttl)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("register_tag(%s, %s) failed: %s", tag, key, exc)

    async def flush_by_tag(self, tag: str) -> int:
        """
        Delete all keys registered under *tag*.
        Returns number of data keys removed (not counting the tag index itself).
        """
        tag_key = f"{_TAG_INDEX_PREFIX}:{tag}"
        r = self._redis.get_client()
        try:
            members: set[bytes] = await r.smembers(tag_key)
            if not members:
                logger.debug("flush_by_tag(%s): no members", tag)
                return 0
            keys = list(members) + [tag_key]
            deleted = await r.delete(*keys)
            data_deleted = deleted - 1  # subtract the tag index key itself
            logger.info("flush_by_tag(%s) deleted %d data keys", tag, data_deleted)
            return max(0, data_deleted)
        except RedisError as exc:
            logger.error("flush_by_tag(%s) failed: %s", tag, exc)
            return 0

    # ------------------------------------------------------------------
    # Model-version flush
    # ------------------------------------------------------------------

    async def flush_by_model(self, model: str) -> int:
        """
        Evict all entries tagged with `model:<model>`.
        Cache setters should call `register_tag(f"model:{model}", key)` at write-time.
        """
        return await self.flush_by_tag(f"model:{model}")

    # ------------------------------------------------------------------
    # Nuclear option
    # ------------------------------------------------------------------

    async def flush_all(self, namespaces: Optional[list[CacheType]] = None) -> int:
        """
        Flush either the given namespaces or, if None, all registered namespaces.
        Does NOT call FLUSHDB — uses SCAN so it's safe on shared Redis instances.
        """
        targets = namespaces if namespaces is not None else list(CacheType)
        tasks = [self.flush_namespace(ct) for ct in targets]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        total = sum(r for r in results if isinstance(r, int))
        logger.warning("flush_all deleted %d total keys across %d namespaces", total, len(targets))
        return total

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    async def count_namespace(self, cache_type: CacheType) -> int:
        """Return approximate key count for a namespace (SCAN-based, not DBSIZE)."""
        prefix = _NAMESPACE_MAP.get(cache_type)
        if not prefix:
            raise ValueError(f"Unknown cache type: {cache_type}")
        r = self._redis.get_client()
        count = 0
        cursor = 0
        try:
            while True:
                cursor, keys = await r.scan(
                    cursor, match=f"{prefix}:*", count=self._scan_count
                )
                count += len(keys)
                if cursor == 0:
                    break
        except RedisError as exc:
            logger.warning("count_namespace(%s) failed: %s", cache_type, exc)
        return count


# Module-level singleton
cache_invalidator = CacheInvalidator()
