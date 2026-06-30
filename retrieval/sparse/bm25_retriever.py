"""
bm25_retriever.py
-----------------
BM25 sparse retriever backed by the ``rank-bm25`` library.

Typical usage
-------------
    corpus = [{"chunk_id": "c1", "doc_id": "d1", "text": "...", "source": "a.pdf"}, ...]
    retriever = BM25Retriever(corpus)
    results = retriever.retrieve("machine learning deployment", top_k=10)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from retrieval.schemas.retrieval_result import ProcessedQuery, RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BM25 retriever
# ---------------------------------------------------------------------------


class BM25Retriever:
    """
    Sparse BM25 retriever using ``rank-bm25``.

    Parameters
    ----------
    corpus:
        List of chunk dicts with keys ``chunk_id``, ``doc_id``, ``text``,
        ``source``, and an optional ``metadata`` dict.
    k1:
        BM25 term-frequency saturation parameter (default 1.5).
    b:
        BM25 length normalisation parameter (default 0.75).
    variant:
        ``"okapi"`` (BM25Okapi), ``"plus"`` (BM25Plus), or ``"l"`` (BM25L).
    """

    def __init__(
        self,
        corpus: List[Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        variant: str = "okapi",
    ) -> None:
        if not corpus:
            raise ValueError("Corpus must not be empty.")

        self._corpus = corpus
        self._k1 = k1
        self._b = b
        self._variant = variant
        self._index = self._build_index(corpus)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: ProcessedQuery | str,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> List[RetrievalResult]:
        """
        Run BM25 retrieval for *query*.

        Parameters
        ----------
        query:
            Either a :class:`ProcessedQuery` or a plain string.
        top_k:
            Maximum number of results to return.
        min_score:
            Filter out results whose BM25 score is below this threshold.

        Returns
        -------
        List[RetrievalResult]
            Results sorted by descending BM25 score, rank-annotated.
        """
        tokens = self._get_tokens(query)
        if not tokens:
            logger.warning("BM25 retrieval received an empty token list; returning [].")
            return []

        t0 = time.perf_counter()
        scores = self._index.get_scores(tokens)
        elapsed = time.perf_counter() - t0

        # Pair (score, corpus_index), sort descending, take top_k
        scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        scored = [(i, s) for i, s in scored if s > min_score][:top_k]

        results: List[RetrievalResult] = []
        for rank, (idx, score) in enumerate(scored, start=1):
            chunk = self._corpus[idx]
            results.append(
                RetrievalResult(
                    chunk_id=chunk["chunk_id"],
                    doc_id=chunk["doc_id"],
                    text=chunk["text"],
                    source=chunk["source"],
                    bm25_score=float(score),
                    bm25_rank=rank,
                    final_score=float(score),
                    retrieval_source=RetrievalSource.BM25,
                    metadata=chunk.get("metadata", {}),
                )
            )

        logger.debug(
            "BM25 retrieved %d results in %.3fms",
            len(results),
            elapsed * 1000,
        )
        return results

    def add_documents(self, new_docs: List[Dict[str, Any]]) -> None:
        """Append new documents and rebuild the index in place."""
        if not new_docs:
            return
        self._corpus.extend(new_docs)
        self._index = self._build_index(self._corpus)
        logger.info("BM25 index rebuilt with %d documents.", len(self._corpus))

    @property
    def corpus_size(self) -> int:
        return len(self._corpus)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_index(self, corpus: List[Dict[str, Any]]):
        try:
            from rank_bm25 import BM25L, BM25Okapi, BM25Plus  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "rank-bm25 is required: pip install rank-bm25"
            ) from exc

        tokenised = [doc["text"].lower().split() for doc in corpus]
        variant_map = {"okapi": BM25Okapi, "plus": BM25Plus, "l": BM25L}
        cls = variant_map.get(self._variant, BM25Okapi)

        kwargs: Dict[str, float] = {}
        if self._variant == "okapi":
            kwargs = {"k1": self._k1, "b": self._b}

        index = cls(tokenised, **kwargs)
        logger.info(
            "Built BM25 (%s) index over %d documents.", self._variant, len(corpus)
        )
        return index

    @staticmethod
    def _get_tokens(query: ProcessedQuery | str) -> List[str]:
        if isinstance(query, str):
            return query.lower().split()
        return query.tokens or query.normalised.lower().split()
