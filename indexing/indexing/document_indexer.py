"""
Document Indexer
================
Orchestrates the full ingestion-to-index pipeline:

  UnifiedDocument
    → chunk  (SemanticChunker | SectionChunker | HybridNodeParser)
    → embed  (BGE | E5 | OpenAI | Voyage)
    → upsert (Qdrant | Weaviate | Milvus | Pinecone)

Features
--------
  • Pluggable chunker, embedder, and vector store (duck-typed interfaces)
  • Document-level deduplication guard (skip already-indexed docs)
  • Parallel embedding with ThreadPoolExecutor
  • Configurable retry on transient upsert failures
  • Progress callbacks for long batch runs
  • Full audit log (indexed / skipped / failed per doc)
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding, EmbeddingBatch

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class IndexerConfig:
    # Parallelism
    embedding_workers: int = 4         # threads for embedding batches
    embedding_batch_size: int = 64     # chunks per embedding call
    upsert_batch_size: int = 256       # chunks per vector store upsert call
    # Resilience
    max_upsert_retries: int = 3
    retry_backoff_base: float = 2.0
    # Behaviour
    skip_existing: bool = True         # skip docs whose content_hash is already indexed
    dry_run: bool = False              # chunk + embed but don't upsert
    # Optional progress callback: fn(completed: int, total: int, doc_id: str)
    progress_callback: Optional[Callable[[int, int, str], None]] = None


@dataclass
class IndexResult:
    doc_id: str
    parent_doc: str
    status: str               # "indexed" | "skipped" | "failed"
    chunk_count: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class BatchIndexReport:
    total_docs: int = 0
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    total_chunks: int = 0
    elapsed_seconds: float = 0.0
    results: list[IndexResult] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"Docs: {self.total_docs} total | "
            f"{self.indexed} indexed | "
            f"{self.skipped} skipped | "
            f"{self.failed} failed | "
            f"{self.total_chunks} chunks | "
            f"{self.elapsed_seconds:.1f}s"
        )


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class DocumentIndexer:
    """
    End-to-end pipeline: document → chunks → embeddings → vector store.

    Parameters
    ----------
    chunker:      Any object with a ``.chunk(doc) → list[Chunk]`` method.
    embedder:     Any object with ``.embed_chunks(chunks) → EmbeddingBatch``
                  and ``.embed_query(text) → list[float]`` methods.
    vector_store: Any object with ``.upsert(chunks, embeddings) → int``
                  and ``.delete_by_doc_id(doc_id)`` methods.
    config:       :class:`IndexerConfig`.
    """

    def __init__(
        self,
        chunker: Any,
        embedder: Any,
        vector_store: Any,
        config: Optional[IndexerConfig] = None,
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.cfg = config or IndexerConfig()
        # In-memory set of already-indexed content hashes (populated from store or external registry)
        self._indexed_hashes: set[str] = set()

    # ------------------------------------------------------------------
    def index_document(self, doc: Any) -> IndexResult:
        """
        Index a single UnifiedDocument.

        Returns an :class:`IndexResult` describing the outcome.
        """
        t0 = time.perf_counter()
        doc_id = self._get_doc_id(doc)
        parent_doc = (getattr(doc, "metadata", {}) or {}).get("file_name", "") \
                     or getattr(doc, "source_path", "")

        # Dedup guard
        content_hash = getattr(doc, "content_hash", "")
        if self.cfg.skip_existing and content_hash and content_hash in self._indexed_hashes:
            logger.info("Skipping already-indexed doc '%s' (hash=%s).", doc_id, content_hash[:12])
            return IndexResult(doc_id=doc_id, parent_doc=parent_doc, status="skipped")

        try:
            chunks = self._chunk(doc, doc_id)
            if not chunks:
                logger.warning("No chunks produced for doc '%s'.", doc_id)
                return IndexResult(doc_id=doc_id, parent_doc=parent_doc, status="skipped")

            embeddings = self._embed(chunks)
            if not self.cfg.dry_run:
                self._upsert(chunks, embeddings)

            if content_hash:
                self._indexed_hashes.add(content_hash)

            elapsed = time.perf_counter() - t0
            logger.info(
                "Indexed '%s': %d chunks in %.2fs.", parent_doc, len(chunks), elapsed
            )
            return IndexResult(
                doc_id=doc_id,
                parent_doc=parent_doc,
                status="indexed",
                chunk_count=len(chunks),
                elapsed_seconds=round(elapsed, 3),
            )

        except Exception as exc:
            logger.error("Failed to index doc '%s': %s", doc_id, exc, exc_info=True)
            return IndexResult(
                doc_id=doc_id,
                parent_doc=parent_doc,
                status="failed",
                error=str(exc),
                elapsed_seconds=round(time.perf_counter() - t0, 3),
            )

    # ------------------------------------------------------------------
    def index_batch(self, docs: list[Any]) -> BatchIndexReport:
        """
        Index a list of UnifiedDocuments sequentially with progress tracking.
        Returns a :class:`BatchIndexReport`.
        """
        report = BatchIndexReport(total_docs=len(docs))
        t0 = time.perf_counter()

        for i, doc in enumerate(docs):
            result = self.index_document(doc)
            report.results.append(result)

            if result.status == "indexed":
                report.indexed += 1
                report.total_chunks += result.chunk_count
            elif result.status == "skipped":
                report.skipped += 1
            else:
                report.failed += 1

            if self.cfg.progress_callback:
                try:
                    self.cfg.progress_callback(i + 1, len(docs), result.doc_id)
                except Exception:
                    pass

        report.elapsed_seconds = round(time.perf_counter() - t0, 3)
        logger.info("Batch index complete. %s", report.summary())
        return report

    # ------------------------------------------------------------------
    def reindex_document(self, doc: Any) -> IndexResult:
        """
        Delete existing chunks for a document and re-index it.
        Useful after source document updates.
        """
        doc_id = self._get_doc_id(doc)
        content_hash = getattr(doc, "content_hash", "")

        # Remove from dedup guard so it re-indexes
        self._indexed_hashes.discard(content_hash)

        if not self.cfg.dry_run:
            try:
                self.vector_store.delete_by_doc_id(doc_id)
                logger.info("Deleted existing vectors for doc '%s'.", doc_id)
            except Exception as exc:
                logger.warning("Could not delete doc '%s' before reindex: %s", doc_id, exc)

        return self.index_document(doc)

    # ------------------------------------------------------------------
    def mark_indexed(self, content_hashes: list[str]) -> None:
        """
        Populate the dedup guard from an external source (e.g. a persistent
        registry loaded at startup) to skip already-indexed documents.
        """
        self._indexed_hashes.update(content_hashes)
        logger.debug("Marked %d hashes as already indexed.", len(content_hashes))

    # ------------------------------------------------------------------
    # Internal pipeline steps
    # ------------------------------------------------------------------

    def _chunk(self, doc: Any, doc_id: str) -> list[Chunk]:
        try:
            return self.chunker.chunk(doc)
        except Exception as exc:
            raise RuntimeError(f"Chunking failed for doc '{doc_id}': {exc}") from exc

    def _embed(self, chunks: list[Chunk]) -> list[Embedding]:
        """
        Embed chunks in parallel batches using ThreadPoolExecutor.
        Returns a flat list of Embedding objects in the same order as chunks.
        """
        cfg = self.cfg
        batch_size = cfg.embedding_batch_size
        batches = [chunks[i: i + batch_size] for i in range(0, len(chunks), batch_size)]

        results: dict[int, list[Embedding]] = {}
        errors: list[str] = []

        with ThreadPoolExecutor(max_workers=cfg.embedding_workers) as executor:
            futures = {
                executor.submit(self._embed_batch, batch): idx
                for idx, batch in enumerate(batches)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    errors.append(str(exc))
                    logger.error("Embedding batch %d failed: %s", idx, exc)

        if errors:
            raise RuntimeError(
                f"Embedding failed for {len(errors)} batch(es): {errors[:3]}"
            )

        ordered: list[Embedding] = []
        for i in range(len(batches)):
            ordered.extend(results[i])
        return ordered

    def _embed_batch(self, chunks: list[Chunk]) -> list[Embedding]:
        batch_result: EmbeddingBatch = self.embedder.embed_chunks(chunks)
        return batch_result.embeddings

    def _upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> None:
        """Upsert with retry on transient failures."""
        cfg = self.cfg
        batch_size = cfg.upsert_batch_size

        for start in range(0, len(chunks), batch_size):
            c_batch = chunks[start: start + batch_size]
            e_batch = embeddings[start: start + batch_size]
            self._upsert_with_retry(c_batch, e_batch)

    def _upsert_with_retry(
        self, chunks: list[Chunk], embeddings: list[Embedding]
    ) -> None:
        last_exc: Exception = RuntimeError("Unknown error")
        for attempt in range(self.cfg.max_upsert_retries):
            try:
                self.vector_store.upsert(chunks, embeddings)
                return
            except Exception as exc:
                wait = self.cfg.retry_backoff_base ** attempt
                logger.warning(
                    "Upsert attempt %d/%d failed: %s. Retrying in %.1fs.",
                    attempt + 1, self.cfg.max_upsert_retries, exc, wait,
                )
                time.sleep(wait)
                last_exc = exc
        raise RuntimeError(
            f"Upsert failed after {self.cfg.max_upsert_retries} retries."
        ) from last_exc

    # ------------------------------------------------------------------
    @staticmethod
    def _get_doc_id(doc: Any) -> str:
        for attr in ("doc_id", "content_hash", "source_path"):
            v = getattr(doc, attr, None)
            if v:
                return str(v)
        return "unknown"
