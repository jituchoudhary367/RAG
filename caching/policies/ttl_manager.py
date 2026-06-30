"""
TTL manager — centralised policy for time-to-live values per cache type.

All cache layers import their TTL from here so policy changes are
applied in a single place without touching individual caches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from caching.schemas.cache_entry import CacheType

logger = logging.getLogger(__name__)


@dataclass
class TTLPolicy:
    """Expiry policy for a single cache type."""

    cache_type: CacheType
    default_ttl: int              # seconds
    min_ttl: int = 60             # 1 minute floor
    max_ttl: int = 90 * 24 * 3600  # 90 days ceiling
    description: str = ""


# ---------------------------------------------------------------------------
# Default policies  (match Phase 8 spec)
# ---------------------------------------------------------------------------

_DEFAULT_POLICIES: dict[CacheType, TTLPolicy] = {
    CacheType.EMBEDDING: TTLPolicy(
        cache_type=CacheType.EMBEDDING,
        default_ttl=30 * 24 * 3600,   # 30 days
        description="Embeddings are stable; invalidate on model upgrade.",
    ),
    CacheType.VECTOR: TTLPolicy(
        cache_type=CacheType.VECTOR,
        default_ttl=24 * 3600,         # 24 hours
        description="ANN results change as the index grows.",
    ),
    CacheType.RETRIEVAL: TTLPolicy(
        cache_type=CacheType.RETRIEVAL,
        default_ttl=24 * 3600,         # 24 hours
        description="Retrieval results are reasonably stable within a day.",
    ),
    CacheType.QUERY: TTLPolicy(
        cache_type=CacheType.QUERY,
        default_ttl=24 * 3600,         # 24 hours
        description="Query normalisation map; same lifetime as retrieval.",
    ),
    CacheType.LLM_RESPONSE: TTLPolicy(
        cache_type=CacheType.LLM_RESPONSE,
        default_ttl=6 * 3600,          # 6 hours
        description="LLM responses expire faster to allow re-generation.",
    ),
    CacheType.CITATION: TTLPolicy(
        cache_type=CacheType.CITATION,
        default_ttl=24 * 3600,         # 24 hours
        description="Citation formatting is stable within a day.",
    ),
}


class TTLManager:
    """
    Centralised TTL policy registry.

    Usage:
        mgr = TTLManager()
        ttl = mgr.get_ttl(CacheType.EMBEDDING)         # → 2592000
        ttl = mgr.get_ttl(CacheType.EMBEDDING, override=7200)  # → 7200
        mgr.update_policy(CacheType.LLM_RESPONSE, default_ttl=3600)
    """

    def __init__(self, policies: Optional[dict[CacheType, TTLPolicy]] = None) -> None:
        self._policies: dict[CacheType, TTLPolicy] = dict(_DEFAULT_POLICIES)
        if policies:
            self._policies.update(policies)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_ttl(
        self,
        cache_type: CacheType,
        override: Optional[int] = None,
    ) -> int:
        """
        Return the effective TTL in seconds for *cache_type*.

        *override* is clamped to [min_ttl, max_ttl] before being returned.
        """
        policy = self._policies.get(cache_type)
        if policy is None:
            logger.warning("No TTL policy for %s — using 3600s fallback", cache_type)
            return 3600

        if override is not None:
            clamped = max(policy.min_ttl, min(override, policy.max_ttl))
            if clamped != override:
                logger.debug(
                    "TTL override %ds clamped to %ds for %s",
                    override,
                    clamped,
                    cache_type,
                )
            return clamped

        return policy.default_ttl

    def get_policy(self, cache_type: CacheType) -> Optional[TTLPolicy]:
        return self._policies.get(cache_type)

    def all_policies(self) -> dict[CacheType, TTLPolicy]:
        return dict(self._policies)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def update_policy(
        self,
        cache_type: CacheType,
        *,
        default_ttl: Optional[int] = None,
        min_ttl: Optional[int] = None,
        max_ttl: Optional[int] = None,
    ) -> None:
        """Update an existing policy in-place (thread-safe for single process)."""
        policy = self._policies.get(cache_type)
        if policy is None:
            raise KeyError(f"No policy registered for {cache_type!r}")
        if default_ttl is not None:
            policy.default_ttl = default_ttl
        if min_ttl is not None:
            policy.min_ttl = min_ttl
        if max_ttl is not None:
            policy.max_ttl = max_ttl
        logger.info("TTL policy updated for %s: %s", cache_type, policy)

    def register_policy(self, policy: TTLPolicy) -> None:
        self._policies[policy.cache_type] = policy
        logger.info("TTL policy registered for %s", policy.cache_type)


# Module-level singleton
ttl_manager = TTLManager()
