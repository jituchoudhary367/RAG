"""
Embedding Factory
=================
Central registry and factory for all embedding providers.

Supported providers
-------------------
Open-source (local inference):
  • ``bge``       – BAAI/bge-large-en-v1.5   (1024-dim)
  • ``e5``        – intfloat/e5-large-v2      (1024-dim)
  • ``gte``       – Alibaba-NLP/gte-large     (1024-dim)

Enterprise / API-backed:
  • ``openai``    – text-embedding-3-large    (3072-dim, configurable)
  • ``voyage``    – voyage-large-2            (1536-dim)

Usage
-----
::

    factory = EmbeddingFactory()

    # By alias
    embedder = factory.get("bge")

    # With overrides
    embedder = factory.get("openai", model="text-embedding-3-small", dimensions=512)

    embeddings = embedder.embed_chunks(chunks)
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Type

logger = logging.getLogger(__name__)

from indexing.embeddings.bge_embeddings import BGEEmbeddings
from indexing.embeddings.e5_embeddings import E5Embeddings
from indexing.embeddings.openai_embeddings import OpenAIEmbeddings

# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------

_REGISTRY: dict[str, dict] = {
    "bge": {
        "cls": BGEEmbeddings,
        "defaults": {
            "model_name": "BAAI/bge-large-en-v1.5",
            "dimension": 1024,
        },
    },
    "e5": {
        "cls": E5Embeddings,
        "defaults": {
            "model_name": "intfloat/e5-large-v2",
            "dimension": 1024,
        },
    },
    "gte": {
        # GTE uses the same SentenceTransformer interface as E5
        "cls": E5Embeddings,
        "defaults": {
            "model_name": "Alibaba-NLP/gte-large",
            "dimension": 1024,
        },
    },
    "openai": {
        "cls": OpenAIEmbeddings,
        "defaults": {
            "model_name": "text-embedding-3-large",
            "dimension": 3072,
        },
    },
    "voyage": {
        "cls": OpenAIEmbeddings,   # Voyage is OpenAI-compatible; override base_url
        "defaults": {
            "model_name": "voyage-large-2",
            "dimension": 1536,
            "base_url": "https://api.voyageai.com/v1",
            "api_key_env": "VOYAGE_API_KEY",
        },
    },
}


class EmbeddingFactory:
    """
    Factory for constructing embedding providers by alias.

    Parameters
    ----------
    cache_instances:
        If True, the same provider+kwargs combination is reused across calls.
        Prevents re-loading model weights when the same provider is requested
        multiple times.
    """

    def __init__(self, cache_instances: bool = True) -> None:
        self._cache: dict[str, Any] = {}
        self._cache_enabled = cache_instances

    # ------------------------------------------------------------------
    def get(self, provider: str, **overrides: Any) -> Any:
        """
        Return an initialised embedding provider instance.

        Parameters
        ----------
        provider: One of ``bge``, ``e5``, ``gte``, ``openai``, ``voyage``.
        **overrides: Keyword arguments forwarded to the provider constructor,
                     taking precedence over registered defaults.

        Raises
        ------
        ValueError  – unknown provider alias.
        RuntimeError – missing dependency or API key.
        """
        provider = provider.lower().strip()
        if provider not in _REGISTRY:
            raise ValueError(
                f"Unknown embedding provider '{provider}'. "
                f"Available: {sorted(_REGISTRY)}"
            )

        entry = _REGISTRY[provider]
        kwargs = {**entry["defaults"], **overrides}
        cache_key = f"{provider}:{sorted(kwargs.items())}"

        if self._cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        cls: Type = entry["cls"]
        instance = cls(**kwargs)
        logger.info("Initialised embedding provider '%s' (%s).", provider, kwargs.get("model_name"))

        if self._cache_enabled:
            self._cache[cache_key] = instance

        return instance

    # ------------------------------------------------------------------
    @staticmethod
    def available_providers() -> list[str]:
        return sorted(_REGISTRY)

    @staticmethod
    def register(alias: str, cls: Type, defaults: dict) -> None:
        """Register a custom embedding provider at runtime."""
        _REGISTRY[alias] = {"cls": cls, "defaults": defaults}
        logger.info("Registered custom embedding provider '%s'.", alias)
