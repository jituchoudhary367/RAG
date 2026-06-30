"""
workers/celery_worker.py

Celery worker definitions for distributed RAG task processing.

Tasks
-----
* ``process_document``  — chunk, embed, and index a single document.
* ``batch_embed``       — embed a batch of text chunks.
* ``rerank_query``      — run the reranking pipeline for a query.
* ``run_confidence``    — run the confidence pipeline for scored results.
"""

from __future__ import annotations

import logging
from typing import Any

from celery import Celery
from celery.utils.log import get_task_logger

from scalability.schemas.cluster_config import CeleryConfig

logger = logging.getLogger(__name__)
task_logger = get_task_logger(__name__)


def create_celery_app(config: CeleryConfig) -> Celery:
    """
    Construct and configure a Celery application from *config*.

    Args:
        config: Celery configuration object.

    Returns:
        Configured :class:`Celery` instance with registered tasks.
    """
    app = Celery("rag_workers", broker=config.broker_url, backend=config.result_backend)

    app.conf.update(
        task_serializer=config.task_serializer,
        result_serializer=config.result_serializer,
        accept_content=list(config.accept_content),
        task_acks_late=config.task_acks_late,
        worker_prefetch_multiplier=config.worker_prefetch_multiplier,
        task_track_started=True,
        task_reject_on_worker_lost=True,     # requeue if worker dies mid-task
        broker_connection_retry_on_startup=True,
        result_expires=3600,                 # 1 hour
    )

    _register_tasks(app, config)
    return app


def _register_tasks(app: Celery, config: CeleryConfig) -> None:
    """Bind all RAG tasks to *app*."""

    @app.task(
        bind=True,
        name="rag.process_document",
        max_retries=config.task_max_retries,
        default_retry_delay=config.task_default_retry_delay_s,
        acks_late=True,
    )
    def process_document(self, document: dict[str, Any]) -> dict[str, Any]:
        """
        End-to-end document ingestion: chunk → embed → index.

        Args:
            document: Dict with at minimum ``id`` and ``text`` keys.

        Returns:
            Dict with ``document_id``, ``chunk_count``, and ``status``.
        """
        doc_id = document.get("id", "unknown")
        task_logger.info("Processing document: %s", doc_id)
        try:
            chunks = _chunk_text(document.get("text", ""), chunk_size=512, overlap=64)
            embeddings = _embed_chunks(chunks)
            _index_chunks(doc_id, chunks, embeddings, document.get("source"))
            return {
                "document_id": doc_id,
                "chunk_count": len(chunks),
                "status": "indexed",
            }
        except Exception as exc:
            task_logger.error("Document processing failed for %s: %s", doc_id, exc)
            raise self.retry(exc=exc) from exc

    @app.task(
        bind=True,
        name="rag.batch_embed",
        max_retries=config.task_max_retries,
        default_retry_delay=config.task_default_retry_delay_s,
        acks_late=True,
    )
    def batch_embed(self, texts: list[str], model: str = "default") -> list[list[float]]:
        """
        Embed a batch of text strings.

        Args:
            texts: List of text strings to embed.
            model: Embedding model identifier.

        Returns:
            List of embedding vectors (one per input text).
        """
        task_logger.info("Embedding %d texts with model '%s'", len(texts), model)
        try:
            return _embed_chunks(texts, model=model)
        except Exception as exc:
            task_logger.error("Batch embed failed: %s", exc)
            raise self.retry(exc=exc) from exc

    @app.task(
        bind=True,
        name="rag.rerank_query",
        max_retries=config.task_max_retries,
        default_retry_delay=config.task_default_retry_delay_s,
        acks_late=True,
    )
    def rerank_query(
        self, query: str, chunks: list[dict[str, Any]], top_k: int = 10
    ) -> list[dict[str, Any]]:
        """
        Rerank retrieved chunks for a query.

        Args:
            query:   User query string.
            chunks:  List of retrieved chunk dicts.
            top_k:   Number of results to return.

        Returns:
            Top-k reranked chunk dicts with ``rerank_score`` and ``rank``.
        """
        task_logger.info("Reranking %d chunks for query: %r", len(chunks), query[:80])
        try:
            from scalability.workers.task_dispatcher import get_rerank_pipeline
            pipeline = get_rerank_pipeline()
            from scalability.schemas.cluster_config import KafkaConfig  # noqa: F401
            # Lazy import from reranking phase
            from reranking.schemas.rerank_result import ChunkInput, RerankerRequest, RerankerType
            request = RerankerRequest(
                query=query,
                chunks=[ChunkInput(**c) for c in chunks],
                top_k=top_k,
                reranker=RerankerType.BGE,
            )
            response = pipeline.run(request)
            return [r.model_dump() for r in response.results]
        except Exception as exc:
            task_logger.error("Rerank task failed: %s", exc)
            raise self.retry(exc=exc) from exc

    @app.task(
        bind=True,
        name="rag.run_confidence",
        max_retries=config.task_max_retries,
        default_retry_delay=config.task_default_retry_delay_s,
        acks_late=True,
    )
    def run_confidence(
        self, query: str, evidence: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Run the confidence pipeline and return the decision.

        Args:
            query:    User query string.
            evidence: List of evidence dicts (reranked chunks).

        Returns:
            ConfidenceResult dict with ``confidence``, ``decision``, etc.
        """
        task_logger.info("Running confidence for query: %r", query[:80])
        try:
            from confidence.pipelines.confidence_pipeline import ConfidencePipeline
            from confidence.schemas.confidence_result import ConfidenceRequest, EvidenceItem
            request = ConfidenceRequest(
                query=query,
                evidence=[EvidenceItem(**e) for e in evidence],
            )
            pipeline = ConfidencePipeline()
            result = pipeline.run(request)
            return result.model_dump()
        except Exception as exc:
            task_logger.error("Confidence task failed: %s", exc)
            raise self.retry(exc=exc) from exc


# ---------------------------------------------------------------------------
# Stub implementations — replace with real embedding / indexing clients
# ---------------------------------------------------------------------------

def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks or [text]


def _embed_chunks(chunks: list[str], model: str = "default") -> list[list[float]]:
    # Replace with actual embedding client call
    return [[0.0] * 1536 for _ in chunks]


def _index_chunks(
    doc_id: str,
    chunks: list[str],
    embeddings: list[list[float]],
    source: Any,
) -> None:
    # Replace with Qdrant / OpenSearch upsert calls
    task_logger.debug("Indexed %d chunks for document %s", len(chunks), doc_id)
