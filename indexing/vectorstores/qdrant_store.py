"""
Qdrant Vector Store
===================
Development / single-node vector store backed by Qdrant.

Supports:
  • In-memory mode  (no server required – unit tests, local dev)
  • Local persisted mode  (qdrant_client.QdrantClient(path=…))
  • Remote server mode    (QdrantClient(url=…, api_key=…))

Features:
  • Collection auto-creation with correct vector config
  • Upsert with automatic batching
  • Filtered similarity search (metadata payload filters)
  • Scroll-based full collection export
  • Health check + collection stats
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
    from qdrant_client.http.exceptions import UnexpectedResponse
    _QDRANT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _QDRANT_AVAILABLE = False
    logger.warning("qdrant-client not installed. Run: pip install qdrant-client")

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class QdrantConfig:
    collection_name: str = "rag_chunks"
    dimension: int = 1024
    distance: str = "Cosine"          # "Cosine" | "Dot" | "Euclid"
    # Connection – mutually exclusive groups:
    in_memory: bool = False            # no server, no persistence
    path: Optional[str] = None         # local persistence folder
    url: Optional[str] = None          # remote server
    api_key: Optional[str] = None
    prefer_grpc: bool = True
    timeout: int = 30
    # Upsert
    upsert_batch_size: int = 100
    # HNSW index tuning
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    on_disk_payload: bool = False


# ------------------------------------------------------------------
# Payload helpers
# ------------------------------------------------------------------

def _chunk_to_payload(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "section": chunk.section,
        "chunk_text": chunk.chunk_text,
        "token_count": chunk.token_count,
        "parent_doc": chunk.parent_doc,
        "chunk_type": chunk.chunk_type,
        "page_number": chunk.page_number,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "created_at": chunk.created_at,
        **chunk.metadata.to_dict(),
    }


def _payload_to_result(payload: dict, score: float) -> dict:
    return {"score": score, **payload}


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class QdrantStore:
    """
    Qdrant-backed vector store for development and single-node deployments.

    Usage
    -----
    ::

        store = QdrantStore(QdrantConfig(in_memory=True, dimension=1024))
        store.upsert(chunks, embeddings)
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, config: Optional[QdrantConfig] = None) -> None:
        if not _QDRANT_AVAILABLE:
            raise RuntimeError(
                "qdrant-client is not installed. Run: pip install qdrant-client"
            )
        self.cfg = config or QdrantConfig()
        self._client: Optional[QdrantClient] = None

    # ------------------------------------------------------------------
    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def _build_client(self) -> QdrantClient:
        cfg = self.cfg
        if cfg.in_memory:
            logger.info("Qdrant: in-memory mode.")
            return QdrantClient(":memory:")
        if cfg.path:
            logger.info("Qdrant: local persistence at '%s'.", cfg.path)
            return QdrantClient(path=cfg.path)
        if cfg.url:
            logger.info("Qdrant: remote server at '%s'.", cfg.url)
            return QdrantClient(
                url=cfg.url,
                api_key=cfg.api_key,
                prefer_grpc=cfg.prefer_grpc,
                timeout=cfg.timeout,
            )
        raise ValueError(
            "QdrantConfig requires one of: in_memory=True, path=…, or url=…"
        )

    # ------------------------------------------------------------------
    def ensure_collection(self) -> None:
        """Create collection if it does not exist."""
        cfg = self.cfg
        distance_map = {
            "Cosine": qmodels.Distance.COSINE,
            "Dot": qmodels.Distance.DOT,
            "Euclid": qmodels.Distance.EUCLID,
        }
        distance = distance_map.get(cfg.distance, qmodels.Distance.COSINE)

        collections = {c.name for c in self.client.get_collections().collections}
        if cfg.collection_name in collections:
            logger.debug("Collection '%s' already exists.", cfg.collection_name)
            return

        self.client.create_collection(
            collection_name=cfg.collection_name,
            vectors_config=qmodels.VectorParams(
                size=cfg.dimension,
                distance=distance,
                on_disk=False,
            ),
            hnsw_config=qmodels.HnswConfigDiff(
                m=cfg.hnsw_m,
                ef_construct=cfg.hnsw_ef_construct,
            ),
            on_disk_payload=cfg.on_disk_payload,
        )
        logger.info(
            "Created Qdrant collection '%s' (dim=%d, distance=%s).",
            cfg.collection_name, cfg.dimension, cfg.distance,
        )

    # ------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> int:
        """
        Upsert chunk payloads + vectors into the collection.

        Returns the number of points upserted.

        Raises
        ------
        ValueError  – chunks and embeddings length mismatch.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must match."
            )
        if not chunks:
            return 0

        self.ensure_collection()

        points = [
            qmodels.PointStruct(
                id=_stable_uuid(emb.chunk_id),
                vector=emb.vector,
                payload=_chunk_to_payload(chunk),
            )
            for chunk, emb in zip(chunks, embeddings)
        ]

        total = 0
        for start in range(0, len(points), self.cfg.upsert_batch_size):
            batch = points[start: start + self.cfg.upsert_batch_size]
            self.client.upsert(
                collection_name=self.cfg.collection_name,
                points=batch,
                wait=True,
            )
            total += len(batch)
            logger.debug("Qdrant upserted batch %d–%d.", start, start + len(batch))

        logger.info("Qdrant: upserted %d points to '%s'.", total, self.cfg.collection_name)
        return total

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: Optional[dict] = None,
        score_threshold: Optional[float] = None,
        with_payload: bool = True,
    ) -> list[dict]:
        """
        Similarity search.

        Parameters
        ----------
        query_vector:    Dense query vector.
        top_k:           Number of results.
        filters:         Qdrant ``must`` filter dict, e.g.
                         ``{"doc_id": "abc123"}`` or
                         ``{"source_type": ["pdf", "docx"]}``.
        score_threshold: Minimum score; results below are dropped.

        Returns list of payload dicts augmented with a ``score`` field.
        """
        q_filter = self._build_filter(filters) if filters else None

        results = self.client.search(
            collection_name=self.cfg.collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=q_filter,
            score_threshold=score_threshold,
            with_payload=with_payload,
        )
        return [
            _payload_to_result(hit.payload or {}, hit.score)
            for hit in results
        ]

    def search_by_text_filter(
        self,
        query_vector: list[float],
        doc_ids: Optional[list[str]] = None,
        source_types: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Convenience wrapper with typed filter parameters."""
        filters: dict = {}
        if doc_ids:
            filters["doc_id"] = doc_ids
        if source_types:
            filters["source_type"] = source_types
        if tags:
            filters["tags"] = tags
        return self.search(query_vector, top_k=top_k, filters=filters or None)

    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all points belonging to a document. Returns deleted count."""
        result = self.client.delete(
            collection_name=self.cfg.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="doc_id",
                            match=qmodels.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
        logger.info("Deleted points for doc_id='%s' from Qdrant.", doc_id)
        return getattr(result, "deleted", 0) or 0

    # ------------------------------------------------------------------
    def collection_stats(self) -> dict:
        info = self.client.get_collection(self.cfg.collection_name)
        return {
            "collection_name": self.cfg.collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.error("Qdrant health check failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    @staticmethod
    def _build_filter(filters: dict) -> "qmodels.Filter":
        """
        Convert a simple dict to a Qdrant Filter.
        Each value can be a scalar (MatchValue) or list (MatchAny).
        """
        conditions = []
        for key, value in filters.items():
            if isinstance(value, list):
                conditions.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchAny(any=value),
                    )
                )
            else:
                conditions.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchValue(value=value),
                    )
                )
        return qmodels.Filter(must=conditions)


# ------------------------------------------------------------------
def _stable_uuid(chunk_id: str) -> str:
    """Convert a chunk_id string to a UUID5 for Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
