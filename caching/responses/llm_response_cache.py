"""
LLM response cache — caches full model responses (text + usage metadata)
keyed on a fingerprint of the prompt, model, and generation params.

Default TTL: 6 hours.
Serialization: msgpack.

Cache key strategy:
  sha256(model + temperature_str + top_p_str + normalised_prompt)[:24]
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from typing import Any, Optional

import msgpack
from redis.exceptions import RedisError

from caching.redis.redis_client import RedisClient

logger = logging.getLogger(__name__)

_NAMESPACE = "llm"
_DEFAULT_TTL = 6 * 3600  # 6 hours


@dataclass(frozen=True)
class GenerationParams:
    model: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    system_prompt: str = ""


def _normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.strip().split())


def _cache_key(prompt: str, params: GenerationParams) -> str:
    fingerprint = (
        f"{params.model}:"
        f"{params.temperature:.4f}:"
        f"{params.top_p:.4f}:"
        f"{params.max_tokens}:"
        f"{params.system_prompt}:"
        f"{_normalize_prompt(prompt)}"
    )
    digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
    return f"{_NAMESPACE}:{digest}"


def _serialize(value: Any) -> bytes:
    return msgpack.packb(value, use_bin_type=True)


def _deserialize(data: bytes) -> Any:
    return msgpack.unpackb(data, raw=False)


class LLMResponseCache:
    """
    Cache for LLM generation outputs.

    Cached payload structure:
        {
            "text": str,
            "model": str,
            "usage": {"prompt_tokens": int, "completion_tokens": int, ...},
            "finish_reason": str,
            "cached": True,
        }

    The `cached: True` flag is injected so downstream consumers can
    distinguish between a live LLM call and a cache hit.

    Usage:
        cache = LLMResponseCache()
        params = GenerationParams(model="claude-3-5-sonnet-20241022", temperature=0.0)

        result = await cache.get(prompt, params)
        if result is None:
            result = await llm_client.generate(prompt, params)
            await cache.set(prompt, result, params)
        return result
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
        prompt: str,
        params: GenerationParams,
    ) -> Optional[dict[str, Any]]:
        key = _cache_key(prompt, params)
        try:
            r = self._redis.get_client()
            raw = await r.get(key)
            if raw is None:
                logger.debug("LLMResponseCache MISS key=%s", key)
                return None
            await r.hincrby(f"{key}:meta", "hit_count", 1)
            logger.debug("LLMResponseCache HIT key=%s", key)
            response = _deserialize(raw)
            response["cached"] = True
            return response
        except RedisError as exc:
            logger.warning("LLMResponseCache.get failed: %s", exc)
            return None

    async def set(
        self,
        prompt: str,
        response: dict[str, Any],
        params: GenerationParams,
        ttl: Optional[int] = None,
    ) -> bool:
        key = _cache_key(prompt, params)
        effective_ttl = ttl if ttl is not None else self._ttl

        # Strip live-only fields before storing
        storable = {k: v for k, v in response.items() if k != "cached"}

        try:
            r = self._redis.get_client()
            async with r.pipeline(transaction=True) as pipe:
                pipe.setex(key, effective_ttl, _serialize(storable))
                pipe.hset(
                    f"{key}:meta",
                    mapping={
                        "model": params.model,
                        "temperature": params.temperature,
                        "hit_count": 0,
                        "prompt_tokens": response.get("usage", {}).get("prompt_tokens", 0),
                        "completion_tokens": response.get("usage", {}).get("completion_tokens", 0),
                    },
                )
                pipe.expire(f"{key}:meta", effective_ttl)
                await pipe.execute()
            logger.debug("LLMResponseCache SET key=%s ttl=%ds", key, effective_ttl)
            return True
        except RedisError as exc:
            logger.warning("LLMResponseCache.set failed: %s", exc)
            return False

    async def delete(self, prompt: str, params: GenerationParams) -> bool:
        key = _cache_key(prompt, params)
        try:
            deleted = await self._redis.get_client().delete(key, f"{key}:meta")
            return deleted > 0
        except RedisError as exc:
            logger.warning("LLMResponseCache.delete failed: %s", exc)
            return False

    async def get_or_generate(
        self,
        prompt: str,
        generate_fn,
        params: GenerationParams,
        ttl: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Return cached response or call *generate_fn* (async) and cache.

        Args:
            generate_fn: async callable(prompt, params) -> dict
        """
        cached = await self.get(prompt, params)
        if cached is not None:
            return cached
        response = await generate_fn(prompt, params)
        await self.set(prompt, response, params, ttl=ttl)
        return response

    # ------------------------------------------------------------------
    # Cost estimation helper
    # ------------------------------------------------------------------

    async def estimated_savings(self, key_pattern: str = f"{_NAMESPACE}:*:meta") -> dict:
        """
        Scan meta hashes and compute estimated token savings from cache hits.
        Returns aggregated stats — use sparingly in production (SCAN-based).
        """
        r = self._redis.get_client()
        total_hits = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        cursor = 0
        try:
            while True:
                cursor, keys = await r.scan(cursor, match=key_pattern, count=100)
                for k in keys:
                    meta = await r.hgetall(k)
                    if meta:
                        hits = int(meta.get(b"hit_count", 0))
                        total_hits += hits
                        total_prompt_tokens += int(meta.get(b"prompt_tokens", 0)) * hits
                        total_completion_tokens += int(meta.get(b"completion_tokens", 0)) * hits
                if cursor == 0:
                    break
        except RedisError as exc:
            logger.warning("estimated_savings scan failed: %s", exc)

        return {
            "total_cache_hits": total_hits,
            "saved_prompt_tokens": total_prompt_tokens,
            "saved_completion_tokens": total_completion_tokens,
            "saved_total_tokens": total_prompt_tokens + total_completion_tokens,
        }
