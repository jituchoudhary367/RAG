"""
Qdrant vector store client — singleton wrapper with collection management.
"""
from __future__ import annotations

from functools import lru_cache

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
)

from config.constants import QDRANT_DEFAULT_COLLECTION
from config.settings import get_settings

settings = get_settings()


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return a cached synchronous Qdrant client."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )


@lru_cache(maxsize=1)
def get_async_qdrant_client() -> AsyncQdrantClient:
    """Return a cached async Qdrant client."""
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )


async def ensure_collection(
    collection_name: str = QDRANT_DEFAULT_COLLECTION,
    vector_size: int | None = None,
    distance: Distance = Distance.COSINE,
) -> None:
    """Create the Qdrant collection if it does not already exist."""
    client = get_async_qdrant_client()
    size = vector_size or settings.embedding_dimension

    existing = await client.get_collections()
    existing_names = [c.name for c in existing.collections]

    if collection_name not in existing_names:
        await client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=size, distance=distance),
        )


async def qdrant_health_check() -> bool:
    """Check Qdrant connectivity."""
    try:
        client = get_async_qdrant_client()
        await client.get_collections()
        return True
    except Exception:
        return False
