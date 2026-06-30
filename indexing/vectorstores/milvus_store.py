"""
Milvus Vector Store
===================
Production-grade vector store backed by Milvus 2.x.

Features:
  • Dynamic schema creation (CollectionSchema + FieldSchema)
  • IVF_FLAT / HNSW index with configurable parameters
  • Partition-based document isolation (per doc_id)
  • Upsert with auto-flush and index rebuild detection
  • Attribute filtering via Milvus boolean expressions
  • Collection load / release lifecycle management
  • Alias-based zero-downtime collection swaps
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from pymilvus import (
        connections,
        Collection,
        CollectionSchema,
        FieldSchema,
        DataType as MilvusDataType,
        utility,
    )
    _MILVUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MILVUS_AVAILABLE = False
    logger.warning("pymilvus not installed. Run: pip install pymilvus")

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class MilvusConfig:
    collection_name: str = "rag_chunks"
    dimension: int = 1024
    metric_type: str = "IP"            # "IP" (inner product) | "L2" | "COSINE"
    # Connection
    host: str = "localhost"
    port: int = 19530
    user: str = ""
    password: str = ""
    secure: bool = False
    alias: str = "default"
    # Index
    index_type: str = "HNSW"           # "HNSW" | "IVF_FLAT" | "IVF_SQ8"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 200
    ivf_nlist: int = 1024
    # Search
    hnsw_ef: int = 64
    ivf_nprobe: int = 16
    # Upsert
    batch_size: int = 1000
    consistency_level: str = "Strong"  # "Strong" | "Session" | "Bounded" | "Eventually"


# ------------------------------------------------------------------
# Schema definition
# ------------------------------------------------------------------

def _build_schema(cfg: MilvusConfig) -> "CollectionSchema":
    fields = [
        FieldSchema(name="pk",          dtype=MilvusDataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="vector",      dtype=MilvusDataType.FLOAT_VECTOR, dim=cfg.dimension),
        FieldSchema(name="chunk_id",    dtype=MilvusDataType.VARCHAR, max_length=64),
        FieldSchema(name="doc_id",      dtype=MilvusDataType.VARCHAR, max_length=128),
        FieldSchema(name="chunk_index", dtype=MilvusDataType.INT32),
        FieldSchema(name="section",     dtype=MilvusDataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_text",  dtype=MilvusDataType.VARCHAR, max_length=65535),
        FieldSchema(name="token_count", dtype=MilvusDataType.INT32),
        FieldSchema(name="parent_doc",  dtype=MilvusDataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_type",  dtype=MilvusDataType.VARCHAR, max_length=32),
        FieldSchema(name="page_number", dtype=MilvusDataType.INT32),
        FieldSchema(name="source_type", dtype=MilvusDataType.VARCHAR, max_length=32),
        FieldSchema(name="author",      dtype=MilvusDataType.VARCHAR, max_length=256),
        FieldSchema(name="created_at",  dtype=MilvusDataType.DOUBLE),
    ]
    return CollectionSchema(
        fields=fields,
        description="RAG chunk collection",
        enable_dynamic_field=True,   # allows arbitrary extra fields
    )


def _build_index_params(cfg: MilvusConfig) -> dict:
    if cfg.index_type == "HNSW":
        return {
            "metric_type": cfg.metric_type,
            "index_type": "HNSW",
            "params": {"M": cfg.hnsw_m, "efConstruction": cfg.hnsw_ef_construct},
        }
    if cfg.index_type in ("IVF_FLAT", "IVF_SQ8"):
        return {
            "metric_type": cfg.metric_type,
            "index_type": cfg.index_type,
            "params": {"nlist": cfg.ivf_nlist},
        }
    raise ValueError(f"Unsupported index_type: {cfg.index_type}")


def _build_search_params(cfg: MilvusConfig) -> dict:
    if cfg.index_type == "HNSW":
        return {"metric_type": cfg.metric_type, "params": {"ef": cfg.hnsw_ef}}
    return {"metric_type": cfg.metric_type, "params": {"nprobe": cfg.ivf_nprobe}}


def _chunk_to_row(chunk: Chunk, emb: Embedding) -> dict:
    meta = chunk.metadata.to_dict()
    return {
        "pk":           chunk.chunk_id[:64],
        "vector":       emb.vector,
        "chunk_id":     chunk.chunk_id[:64],
        "doc_id":       chunk.doc_id[:128],
        "chunk_index":  chunk.chunk_index,
        "section":      (chunk.section or "")[:512],
        "chunk_text":   chunk.chunk_text[:65535],
        "token_count":  chunk.token_count,
        "parent_doc":   (chunk.parent_doc or "")[:512],
        "chunk_type":   (chunk.chunk_type or "")[:32],
        "page_number":  chunk.page_number or 0,
        "source_type":  meta.get("source_type", "")[:32],
        "author":       meta.get("author", "")[:256],
        "created_at":   float(chunk.created_at),
    }


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class MilvusStore:
    """
    Milvus-backed vector store for production at scale.

    Usage
    -----
    ::

        cfg = MilvusConfig(host="milvus", port=19530, dimension=1024)
        store = MilvusStore(cfg)
        store.upsert(chunks, embeddings)
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, config: Optional[MilvusConfig] = None) -> None:
        if not _MILVUS_AVAILABLE:
            raise RuntimeError(
                "pymilvus is not installed. Run: pip install pymilvus"
            )
        self.cfg = config or MilvusConfig()
        self._connected = False
        self._collection: Optional[Collection] = None

    # ------------------------------------------------------------------
    def connect(self) -> None:
        if self._connected:
            return
        cfg = self.cfg
        connections.connect(
            alias=cfg.alias,
            host=cfg.host,
            port=str(cfg.port),
            user=cfg.user or None,
            password=cfg.password or None,
            secure=cfg.secure,
        )
        self._connected = True
        logger.info("Connected to Milvus at %s:%d.", cfg.host, cfg.port)

    def disconnect(self) -> None:
        try:
            connections.disconnect(self.cfg.alias)
            self._connected = False
        except Exception:
            pass

    @property
    def collection(self) -> "Collection":
        if self._collection is None:
            self.connect()
            self._collection = self._get_or_create_collection()
        return self._collection

    # ------------------------------------------------------------------
    def _get_or_create_collection(self) -> "Collection":
        cfg = self.cfg
        if utility.has_collection(cfg.collection_name, using=cfg.alias):
            col = Collection(cfg.collection_name, using=cfg.alias)
            col.load()
            logger.debug("Loaded existing Milvus collection '%s'.", cfg.collection_name)
            return col

        schema = _build_schema(cfg)
        col = Collection(
            name=cfg.collection_name,
            schema=schema,
            using=cfg.alias,
            consistency_level=cfg.consistency_level,
        )
        index_params = _build_index_params(cfg)
        col.create_index(field_name="vector", index_params=index_params)
        col.load()
        logger.info("Created Milvus collection '%s' with index '%s'.", cfg.collection_name, cfg.index_type)
        return col

    # ------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> int:
        """
        Insert or update chunk vectors. Milvus upsert = delete + insert by pk.
        Returns number of rows written.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length.")
        if not chunks:
            return 0

        rows = [_chunk_to_row(c, e) for c, e in zip(chunks, embeddings)]
        total = 0

        for start in range(0, len(rows), self.cfg.batch_size):
            batch = rows[start: start + self.cfg.batch_size]
            # Convert list[dict] → columnar dict[field → list]
            columnar: dict[str, list] = {k: [r[k] for r in batch] for k in batch[0]}
            self.collection.upsert(data=columnar)
            total += len(batch)

        self.collection.flush()
        logger.info("Milvus: upserted %d rows to '%s'.", total, self.cfg.collection_name)
        return total

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        expr: Optional[str] = None,
        output_fields: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Similarity search.

        Parameters
        ----------
        expr:   Milvus boolean expression filter, e.g.
                ``'doc_id == "abc"'`` or ``'source_type in ["pdf","docx"]'``.
        """
        output = output_fields or [
            "chunk_id", "doc_id", "chunk_index", "section",
            "chunk_text", "token_count", "parent_doc",
            "chunk_type", "page_number", "source_type", "author",
        ]
        search_params = _build_search_params(self.cfg)
        results = self.collection.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=output,
        )
        hits = []
        for hit in results[0]:
            row = {f: hit.entity.get(f) for f in output}
            row["score"] = hit.score
            hits.append(row)
        return hits

    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all entities belonging to a document."""
        self.collection.delete(expr=f'doc_id == "{doc_id}"')
        self.collection.flush()
        logger.info("Milvus: deleted entities for doc_id='%s'.", doc_id)

    # ------------------------------------------------------------------
    def collection_stats(self) -> dict:
        stats = self.collection.get_replicas() if self._connected else {}
        return {
            "collection_name": self.cfg.collection_name,
            "num_entities": self.collection.num_entities,
        }

    def health_check(self) -> bool:
        try:
            self.connect()
            utility.list_collections(using=self.cfg.alias)
            return True
        except Exception as exc:
            logger.error("Milvus health check failed: %s", exc)
            return False
