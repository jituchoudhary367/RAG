"""
vector_retriever.py
-------------------
Dense vector retriever backed by Qdrant.

Supports both:
  - ``SentenceTransformerEmbedder`` (local, no API key required)
  - ``OpenAIEmbedder``              (requires ``OPENAI_API_KEY``)
  - ``VoyageEmbedder``              (requires ``VOYAGE_API_KEY``)

Qdrant collection schema
------------------------
Each point must have a payload with at least:
  ``{"chunk_id": str, "doc_id": str, "text": str, "source": str}``
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from retrieval.schemas.retrieval_result import ProcessedQuery, RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedder abstraction
# ---------------------------------------------------------------------------


class BaseEmbedder(ABC):
    """Common interface for all embedding backends."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts; returns one vector per text."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced embeddings."""


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local embedder using Sentence Transformers.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier (default: ``"all-MiniLM-L6-v2"``).
    device:
        ``"cpu"``, ``"cuda"``, or ``"mps"``.  ``None`` auto-detects.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required: pip install sentence-transformers"
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)
        self._dim: int = self._model.get_sentence_embedding_dimension()  # type: ignore
        logger.info("Loaded SentenceTransformer '%s' (dim=%d).", model_name, self._dim)

    def embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vecs.tolist()

    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbedder(BaseEmbedder):
    """Embedder backed by the OpenAI Embeddings API.

    Parameters
    ----------
    model:
        OpenAI embedding model (default: ``"text-embedding-3-small"``).
    api_key:
        Falls back to the ``OPENAI_API_KEY`` environment variable.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
    ) -> None:
        try:
            import openai  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("openai is required: pip install openai") from exc

        self._client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self._model = model
        self._dim = 1536 if "3-small" in model else 3072

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dim


class VoyageEmbedder(BaseEmbedder):
    """Embedder backed by the Voyage AI Embeddings API.

    Parameters
    ----------
    model:
        Voyage model name (default: ``"voyage-3"``).
    api_key:
        Falls back to ``VOYAGE_API_KEY`` env var.
    input_type:
        ``"query"`` or ``"document"`` – passed to the API for asymmetric search.
    """

    _DIM_MAP: Dict[str, int] = {
        "voyage-3": 1024,
        "voyage-3-lite": 512,
        "voyage-large-2": 1536,
    }

    def __init__(
        self,
        model: str = "voyage-3",
        api_key: Optional[str] = None,
        input_type: str = "query",
    ) -> None:
        try:
            import voyageai  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("voyageai is required: pip install voyageai") from exc

        self._client = voyageai.Client(api_key=api_key or os.environ["VOYAGE_API_KEY"])
        self._model = model
        self._input_type = input_type
        self._dim = self._DIM_MAP.get(model, 1024)

    def embed(self, texts: List[str]) -> List[List[float]]:
        result = self._client.embed(texts, model=self._model, input_type=self._input_type)
        return result.embeddings

    @property
    def dimension(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# Qdrant-backed vector retriever
# ---------------------------------------------------------------------------


class VectorRetriever:
    """
    Retrieves semantically similar chunks from a Qdrant collection.

    Parameters
    ----------
    collection_name:
        Name of the Qdrant collection to query.
    embedder:
        An :class:`BaseEmbedder` instance.
    qdrant_url:
        URL of the Qdrant server (default ``http://localhost:6333``).
    qdrant_api_key:
        Optional API key for Qdrant Cloud.
    score_threshold:
        Minimum cosine similarity to include in results.
    """

    def __init__(
        self,
        collection_name: str,
        embedder: BaseEmbedder,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        score_threshold: float = 0.0,
    ) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "qdrant-client is required: pip install qdrant-client"
            ) from exc

        self._collection = collection_name
        self._embedder = embedder
        self._score_threshold = score_threshold
        self._client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
        logger.info(
            "VectorRetriever connected to Qdrant at '%s', collection='%s'.",
            qdrant_url,
            collection_name,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: ProcessedQuery | str,
        top_k: int = 10,
    ) -> List[RetrievalResult]:
        """
        Embed *query* and perform an ANN search against Qdrant.

        Parameters
        ----------
        query:
            :class:`ProcessedQuery` or raw string.
        top_k:
            Maximum number of results.

        Returns
        -------
        List[RetrievalResult]
            Results sorted by descending cosine similarity, rank-annotated.
        """
        query_text = query if isinstance(query, str) else query.effective_text

        t0 = time.perf_counter()
        embedding = self._embedder.embed([query_text])[0]
        embed_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=embedding,
            limit=top_k,
            score_threshold=self._score_threshold,
            with_payload=True,
        )
        search_ms = (time.perf_counter() - t1) * 1000

        results: List[RetrievalResult] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            results.append(
                RetrievalResult(
                    chunk_id=payload.get("chunk_id", str(hit.id)),
                    doc_id=payload.get("doc_id", ""),
                    text=payload.get("text", ""),
                    source=payload.get("source", ""),
                    vector_score=float(hit.score),
                    vector_rank=rank,
                    final_score=float(hit.score),
                    retrieval_source=RetrievalSource.VECTOR,
                    metadata=payload.get("metadata", {}),
                )
            )

        logger.debug(
            "VectorRetriever: embed=%.1fms  search=%.1fms  results=%d",
            embed_ms,
            search_ms,
            len(results),
        )
        return results

    def upsert(self, documents: List[Dict[str, Any]]) -> None:
        """
        Embed and upsert *documents* into the Qdrant collection.

        Each document dict must contain: ``chunk_id``, ``doc_id``,
        ``text``, ``source``, and optionally ``metadata``.
        """
        from qdrant_client.models import PointStruct  # type: ignore

        texts = [d["text"] for d in documents]
        embeddings = self._embedder.embed(texts)

        points = [
            PointStruct(
                id=i,
                vector=emb,
                payload={
                    "chunk_id": doc["chunk_id"],
                    "doc_id": doc["doc_id"],
                    "text": doc["text"],
                    "source": doc["source"],
                    "metadata": doc.get("metadata", {}),
                },
            )
            for i, (doc, emb) in enumerate(zip(documents, embeddings))
        ]
        self._client.upsert(collection_name=self._collection, points=points)
        logger.info("Upserted %d points into collection '%s'.", len(points), self._collection)
