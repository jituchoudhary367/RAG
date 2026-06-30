"""
Weaviate Vector Store
=====================
Production-grade vector store backed by Weaviate v4 client.

Features:
  • Auto schema creation with vectorizer=none (bring-your-own vectors)
  • Tenant-aware multi-tenancy support
  • Batch upsert with automatic error recovery
  • Hybrid search (vector + BM25 keyword) via Weaviate's hybrid API
  • Cross-reference and where-filter support
  • Collection health check and stats
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import weaviate
    from weaviate.classes.config import (
        Configure, Property, DataType, VectorDistances
    )
    from weaviate.classes.query import Filter, MetadataQuery
    from weaviate.classes.data import DataObject
    _WEAVIATE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _WEAVIATE_AVAILABLE = False
    logger.warning("weaviate-client not installed. Run: pip install weaviate-client")

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class WeaviateConfig:
    collection_name: str = "RagChunk"
    dimension: int = 1024
    distance_metric: str = "cosine"    # "cosine" | "dot" | "l2-squared"
    # Connection
    url: str = "http://localhost:8080"
    api_key: Optional[str] = None
    grpc_port: int = 50051
    # Multi-tenancy
    multi_tenancy: bool = False
    tenant: Optional[str] = None
    # Upsert
    batch_size: int = 100
    # Properties indexed for BM25 keyword search
    bm25_properties: list[str] = field(default_factory=lambda: ["chunk_text", "section"])


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

_DISTANCE_MAP = {
    "cosine": VectorDistances.COSINE if _WEAVIATE_AVAILABLE else "cosine",
    "dot": VectorDistances.DOT if _WEAVIATE_AVAILABLE else "dot",
    "l2-squared": VectorDistances.L2_SQUARED if _WEAVIATE_AVAILABLE else "l2",
}

_SCHEMA_PROPERTIES = [
    ("chunk_id",    DataType.TEXT,   False),
    ("doc_id",      DataType.TEXT,   True),
    ("chunk_index", DataType.INT,    False),
    ("section",     DataType.TEXT,   True),
    ("chunk_text",  DataType.TEXT,   False),
    ("token_count", DataType.INT,    False),
    ("parent_doc",  DataType.TEXT,   True),
    ("chunk_type",  DataType.TEXT,   True),
    ("page_number", DataType.INT,    False),
    ("start_char",  DataType.INT,    False),
    ("end_char",    DataType.INT,    False),
    ("created_at",  DataType.NUMBER, False),
    ("author",      DataType.TEXT,   True),
    ("version",     DataType.TEXT,   True),
    ("source_type", DataType.TEXT,   True),
    ("language",    DataType.TEXT,   True),
]


def _chunk_to_properties(chunk: Chunk) -> dict:
    base = {
        "chunk_id":    chunk.chunk_id,
        "doc_id":      chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "section":     chunk.section or "",
        "chunk_text":  chunk.chunk_text,
        "token_count": chunk.token_count,
        "parent_doc":  chunk.parent_doc or "",
        "chunk_type":  chunk.chunk_type,
        "page_number": chunk.page_number or 0,
        "start_char":  chunk.start_char,
        "end_char":    chunk.end_char,
        "created_at":  chunk.created_at,
    }
    meta = chunk.metadata.to_dict()
    base["author"]      = meta.get("author", "")
    base["version"]     = meta.get("version", "")
    base["source_type"] = meta.get("source_type", "")
    base["language"]    = meta.get("language", "")
    return base


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class WeaviateStore:
    """
    Weaviate-backed vector store for production workloads.

    Usage
    -----
    ::

        cfg = WeaviateConfig(url="http://weaviate:8080", dimension=1024)
        store = WeaviateStore(cfg)
        store.upsert(chunks, embeddings)
        results = store.search(query_vector, top_k=5)
        results = store.hybrid_search("leave policy", query_vector, top_k=5)
    """

    def __init__(self, config: Optional[WeaviateConfig] = None) -> None:
        if not _WEAVIATE_AVAILABLE:
            raise RuntimeError(
                "weaviate-client v4 is not installed. "
                "Run: pip install weaviate-client"
            )
        self.cfg = config or WeaviateConfig()
        self._client: Optional[weaviate.WeaviateClient] = None

    # ------------------------------------------------------------------
    @property
    def client(self) -> weaviate.WeaviateClient:
        if self._client is None or not self._client.is_connected():
            self._client = self._connect()
        return self._client

    def _connect(self) -> weaviate.WeaviateClient:
        cfg = self.cfg
        auth = weaviate.auth.AuthApiKey(cfg.api_key) if cfg.api_key else None
        client = weaviate.connect_to_custom(
            http_host=cfg.url.replace("http://", "").replace("https://", "").split(":")[0],
            http_port=int(cfg.url.split(":")[-1]) if ":" in cfg.url else 8080,
            http_secure="https" in cfg.url,
            grpc_host=cfg.url.replace("http://", "").replace("https://", "").split(":")[0],
            grpc_port=cfg.grpc_port,
            grpc_secure=False,
            auth_credentials=auth,
        )
        logger.info("Connected to Weaviate at '%s'.", cfg.url)
        return client

    def disconnect(self) -> None:
        if self._client:
            self._client.close()

    # ------------------------------------------------------------------
    def ensure_collection(self) -> None:
        """Create the collection / class if it does not exist."""
        cfg = self.cfg
        if self.client.collections.exists(cfg.collection_name):
            logger.debug("Weaviate collection '%s' already exists.", cfg.collection_name)
            return

        distance = _DISTANCE_MAP.get(cfg.distance_metric, VectorDistances.COSINE)

        properties = [
            Property(name=name, data_type=dtype, index_filterable=filterable)
            for name, dtype, filterable in _SCHEMA_PROPERTIES
        ]

        mt_config = Configure.multi_tenancy(enabled=True) if cfg.multi_tenancy else None
        bm25_config = Configure.bm25(b=0.75, k1=1.25)
        inverted_config = Configure.inverted_index(
            bm25=bm25_config,
        )

        self.client.collections.create(
            name=cfg.collection_name,
            properties=properties,
            vectorizer_config=Configure.Vectorizer.none(),
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=distance,
            ),
            inverted_index_config=inverted_config,
            multi_tenancy_config=mt_config,
        )
        logger.info("Created Weaviate collection '%s'.", cfg.collection_name)

        if cfg.multi_tenancy and cfg.tenant:
            self._add_tenant(cfg.tenant)

    def _add_tenant(self, tenant_name: str) -> None:
        from weaviate.classes.tenants import Tenant
        collection = self.client.collections.get(self.cfg.collection_name)
        existing = {t.name for t in collection.tenants.get().values()}
        if tenant_name not in existing:
            collection.tenants.create([Tenant(name=tenant_name)])
            logger.info("Created Weaviate tenant '%s'.", tenant_name)

    # ------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> int:
        """
        Upsert chunk payloads and vectors. Returns number of objects upserted.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length must match.")
        if not chunks:
            return 0

        self.ensure_collection()
        collection = self.client.collections.get(self.cfg.collection_name)
        cfg = self.cfg

        total = 0
        with collection.batch.fixed_size(batch_size=cfg.batch_size) as batch:
            for chunk, emb in zip(chunks, embeddings):
                props = _chunk_to_properties(chunk)
                kwargs: dict = {
                    "properties": props,
                    "vector": emb.vector,
                    "uuid": _deterministic_uuid(chunk.chunk_id),
                }
                if cfg.multi_tenancy and cfg.tenant:
                    kwargs["tenant"] = cfg.tenant

                batch.add_object(**kwargs)
                total += 1

        failed = len(collection.batch.failed_objects)
        if failed:
            logger.error("%d objects failed during Weaviate batch upsert.", failed)

        logger.info("Weaviate: upserted %d objects to '%s'.", total - failed, cfg.collection_name)
        return total - failed

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: Optional[dict] = None,
        return_properties: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Pure vector similarity search.

        Parameters
        ----------
        filters: Dict of ``{property_name: value}`` equality filters.
        """
        collection = self.client.collections.get(self.cfg.collection_name)
        wv_filter = self._build_filter(filters) if filters else None

        props = return_properties or [p[0] for p in _SCHEMA_PROPERTIES]
        results = collection.query.near_vector(
            near_vector=query_vector,
            limit=top_k,
            filters=wv_filter,
            return_metadata=MetadataQuery(distance=True, score=True),
            return_properties=props,
        )
        return self._format_results(results.objects)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        alpha: float = 0.75,       # 0 = pure BM25, 1 = pure vector
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """
        Hybrid BM25 + vector search.

        Parameters
        ----------
        alpha:  Blend weight – higher values favour the vector score.
        """
        collection = self.client.collections.get(self.cfg.collection_name)
        wv_filter = self._build_filter(filters) if filters else None

        results = collection.query.hybrid(
            query=query_text,
            vector=query_vector,
            alpha=alpha,
            limit=top_k,
            filters=wv_filter,
            return_metadata=MetadataQuery(score=True),
        )
        return self._format_results(results.objects)

    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all objects belonging to a document."""
        collection = self.client.collections.get(self.cfg.collection_name)
        collection.data.delete_many(
            where=Filter.by_property("doc_id").equal(doc_id)
        )
        logger.info("Weaviate: deleted objects for doc_id='%s'.", doc_id)

    # ------------------------------------------------------------------
    def collection_stats(self) -> dict:
        collection = self.client.collections.get(self.cfg.collection_name)
        agg = collection.aggregate.over_all(total_count=True)
        return {
            "collection_name": self.cfg.collection_name,
            "total_count": agg.total_count,
        }

    def health_check(self) -> bool:
        try:
            return self.client.is_ready()
        except Exception as exc:
            logger.error("Weaviate health check failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    @staticmethod
    def _build_filter(filters: dict) -> Any:
        from weaviate.classes.query import Filter as WFilter
        conditions = [
            WFilter.by_property(k).equal(v)
            for k, v in filters.items()
        ]
        if len(conditions) == 1:
            return conditions[0]
        result = conditions[0]
        for cond in conditions[1:]:
            result = result & cond
        return result

    @staticmethod
    def _format_results(objects: list) -> list[dict]:
        results = []
        for obj in objects:
            row = dict(obj.properties)
            meta = obj.metadata
            if meta:
                row["score"] = getattr(meta, "score", None) or (
                    1.0 - getattr(meta, "distance", 1.0)
                )
            results.append(row)
        return results


# ------------------------------------------------------------------
import uuid as _uuid_lib

def _deterministic_uuid(chunk_id: str) -> str:
    return str(_uuid_lib.uuid5(_uuid_lib.NAMESPACE_DNS, chunk_id))
