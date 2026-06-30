"""
Canonical schemas for cache entries — shared across all cache layers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class CacheType(str, Enum):
    EMBEDDING = "embedding"
    RETRIEVAL = "retrieval"
    LLM_RESPONSE = "llm_response"
    CITATION = "citation"
    VECTOR = "vector"
    QUERY = "query"


class CacheEntry(BaseModel):
    """
    Universal cache envelope stored in Redis for every cache type.
    The `value` field holds the serialised payload (msgpack bytes decoded
    as a Python object when read back from Redis).
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    cache_key: str = Field(..., description="Deterministic hash of the cache input")
    cache_type: CacheType
    value: Any = Field(..., description="Cached payload — already deserialised")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    expires_at: Optional[datetime] = Field(
        default=None,
        description="UTC expiry time; None means no expiry",
    )
    ttl: Optional[int] = Field(
        default=None,
        ge=1,
        description="Time-to-live in seconds from created_at",
    )
    hit_count: int = Field(default=0, ge=0, description="Number of times this entry was served")
    source_hash: Optional[str] = Field(
        default=None,
        description="Hash of the raw input that produced this entry (for audit)",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary extra context (model name, chunk IDs, etc.)",
    )

    @model_validator(mode="after")
    def derive_expires_at(self) -> CacheEntry:
        from datetime import timedelta

        if self.ttl is not None and self.expires_at is None:
            self.expires_at = self.created_at + timedelta(seconds=self.ttl)
        return self

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    def remaining_ttl(self) -> Optional[int]:
        """Seconds until expiry; None if no expiry; 0 if already expired."""
        if self.expires_at is None:
            return None
        delta = (self.expires_at - datetime.now(timezone.utc)).total_seconds()
        return max(0, int(delta))

    model_config = {"use_enum_values": True}


class CacheStats(BaseModel):
    """Aggregated statistics for a cache namespace."""

    cache_type: CacheType
    total_keys: int = 0
    total_hits: int = 0
    total_misses: int = 0
    hit_rate: float = 0.0
    avg_ttl_remaining: Optional[float] = None
    memory_used_bytes: Optional[int] = None

    @classmethod
    def compute_hit_rate(cls, hits: int, misses: int) -> float:
        total = hits + misses
        return round(hits / total, 4) if total > 0 else 0.0
