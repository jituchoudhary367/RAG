"""
Pinecone Vector Store
=====================
Production-grade managed vector store backed by Pinecone (v3 SDK).

Features:
  • Serverless and pod-based index creation
  • Namespace-based document isolation
  • Upsert with automatic batching (Pinecone 100-vector limit)
  • Sparse-dense hybrid search (Pinecone sparse values)
  • Metadata filter support (Pinecone filter dict)
  • Index stats and health check
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from pinecone import Pinecone, ServerlessSpec, PodSpec
    _PINECONE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PINECONE_AVAILABLE = False
    logger.warning("pinecone not installed. Run: pip install pinecone")

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class PineconeConfig:
    index_name: str = "rag-chunks"
    dimension: int = 1024
    metric: str = "cosine"            # "cosine" | "dotproduct" | "euclidean"
    # Authentication
    api_key_env: str = "PINECONE_API_KEY"
    # Deployment
    serverless: bool = True
    cloud: str = "aws"
    region: str = "us-east-1"
    # Pod-based (used when serverless=False)
    environment: str = "us-east1-gcp"
    pod_type: str = "p1.x1"
    pods: int = 1
    replicas: int = 1
    shards: int = 1
    # Namespace
    namespace: str = ""               # empty = default namespace
    # Upsert
    batch_size: int = 100             # Pinecone hard limit is 100 vectors/req
    upsert_timeout: int = 60
    # Index readiness polling
    readiness_timeout: int = 300
    readiness_poll_interval: int = 10


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _chunk_to_vector(chunk: Chunk, emb: Embedding) -> dict:
    meta = chunk.metadata.to_dict()
    metadata = {
        "chunk_id":    chunk.chunk_id,
        "doc_id":      chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "section":     chunk.section or "",
        "chunk_text":  chunk.chunk_text[:4096],   # Pinecone metadata value limit ~40KB
        "token_count": chunk.token_count,
        "parent_doc":  chunk.parent_doc or "",
        "chunk_type":  chunk.chunk_type,
        "source_type": meta.get("source_type", ""),
        "author":      meta.get("author", ""),
        "language":    meta.get("language", ""),
        "created_at":  float(chunk.created_at),
    }
    return {
        "id":       chunk.chunk_id,
        "values":   emb.vector,
        "metadata": metadata,
    }


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class PineconeStore:
    """
    Pinecone-backed managed vector store.

    Usage
    -----
    ::

        cfg = PineconeConfig(index_name="rag-prod", dimension=3072)
        store = PineconeStore(cfg)
        store.upsert(chunks, embeddings)
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, config: Optional[PineconeConfig] = None) -> None:
        if not _PINECONE_AVAILABLE:
            raise RuntimeError(
                "pinecone is not installed. Run: pip install pinecone"
            )
        self.cfg = config or PineconeConfig()
        api_key = os.environ.get(self.cfg.api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"Pinecone API key not found. "
                f"Set the '{self.cfg.api_key_env}' environment variable."
            )
        self._pc = Pinecone(api_key=api_key)
        self._index = None

    # ------------------------------------------------------------------
    @property
    def index(self):
        if self._index is None:
            self._index = self._get_or_create_index()
        return self._index

    def _get_or_create_index(self):
        cfg = self.cfg
        existing = {idx.name for idx in self._pc.list_indexes()}

        if cfg.index_name not in existing:
            logger.info("Creating Pinecone index '%s'.", cfg.index_name)
            if cfg.serverless:
                spec = ServerlessSpec(cloud=cfg.cloud, region=cfg.region)
            else:
                spec = PodSpec(
                    environment=cfg.environment,
                    pod_type=cfg.pod_type,
                    pods=cfg.pods,
                    replicas=cfg.replicas,
                    shards=cfg.shards,
                )
            self._pc.create_index(
                name=cfg.index_name,
                dimension=cfg.dimension,
                metric=cfg.metric,
                spec=spec,
            )
            self._wait_for_ready()

        idx = self._pc.Index(cfg.index_name)
        logger.info("Pinecone index '%s' ready.", cfg.index_name)
        return idx

    def _wait_for_ready(self) -> None:
        cfg = self.cfg
        deadline = time.time() + cfg.readiness_timeout
        while time.time() < deadline:
            desc = self._pc.describe_index(cfg.index_name)
            if getattr(desc.status, "ready", False):
                return
            logger.debug("Waiting for Pinecone index to become ready…")
            time.sleep(cfg.readiness_poll_interval)
        raise TimeoutError(
            f"Pinecone index '{cfg.index_name}' not ready after "
            f"{cfg.readiness_timeout}s."
        )

    # ------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> int:
        """
        Upsert chunk vectors. Returns number of vectors upserted.
        Pinecone upsert is idempotent: same vector ID = overwrite.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length.")
        if not chunks:
            return 0

        vectors = [_chunk_to_vector(c, e) for c, e in zip(chunks, embeddings)]
        total = 0

        for start in range(0, len(vectors), self.cfg.batch_size):
            batch = vectors[start: start + self.cfg.batch_size]
            self.index.upsert(
                vectors=batch,
                namespace=self.cfg.namespace,
            )
            total += len(batch)
            logger.debug("Pinecone upserted batch %d–%d.", start, start + len(batch))

        logger.info(
            "Pinecone: upserted %d vectors to index '%s' (ns='%s').",
            total, self.cfg.index_name, self.cfg.namespace or "default",
        )
        return total

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: Optional[dict] = None,
        include_metadata: bool = True,
    ) -> list[dict]:
        """
        Vector similarity search with optional metadata filtering.

        Parameters
        ----------
        filters: Pinecone metadata filter dict, e.g.
                 ``{"doc_id": {"$eq": "abc"}}`` or
                 ``{"source_type": {"$in": ["pdf", "docx"]}}``.
        """
        kwargs: dict = {
            "vector": query_vector,
            "top_k": top_k,
            "namespace": self.cfg.namespace,
            "include_metadata": include_metadata,
            "include_values": False,
        }
        if filters:
            kwargs["filter"] = filters

        response = self.index.query(**kwargs)
        results = []
        for match in response.matches:
            row = dict(match.metadata or {})
            row["score"] = match.score
            row["id"] = match.id
            results.append(row)
        return results

    def search_with_simple_filter(
        self,
        query_vector: list[float],
        doc_id: Optional[str] = None,
        source_types: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Convenience wrapper that builds the Pinecone filter dict."""
        filters: dict = {}
        if doc_id:
            filters["doc_id"] = {"$eq": doc_id}
        if source_types:
            filters["source_type"] = {"$in": source_types}
        return self.search(query_vector, top_k=top_k, filters=filters or None)

    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vectors belonging to a document."""
        self.index.delete(
            filter={"doc_id": {"$eq": doc_id}},
            namespace=self.cfg.namespace,
        )
        logger.info("Pinecone: deleted vectors for doc_id='%s'.", doc_id)

    def delete_by_ids(self, chunk_ids: list[str]) -> None:
        """Delete specific chunk IDs."""
        for start in range(0, len(chunk_ids), 1000):
            batch = chunk_ids[start: start + 1000]
            self.index.delete(ids=batch, namespace=self.cfg.namespace)

    # ------------------------------------------------------------------
    def index_stats(self) -> dict:
        stats = self.index.describe_index_stats()
        return {
            "index_name": self.cfg.index_name,
            "dimension": stats.dimension,
            "total_vector_count": stats.total_vector_count,
            "namespaces": {
                ns: info.vector_count
                for ns, info in (stats.namespaces or {}).items()
            },
        }

    def health_check(self) -> bool:
        try:
            self.index.describe_index_stats()
            return True
        except Exception as exc:
            logger.error("Pinecone health check failed: %s", exc)
            return False
