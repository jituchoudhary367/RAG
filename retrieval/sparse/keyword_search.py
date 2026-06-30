"""
keyword_search.py
-----------------
Thin façade over :class:`BM25Retriever` that accepts raw string queries,
runs them through :class:`QueryProcessor`, and returns ranked results.

Suitable for direct use when callers do not need the full hybrid pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from retrieval.query.query_processor import QueryProcessor
from retrieval.schemas.retrieval_result import RetrievalResult
from retrieval.sparse.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class KeywordSearch:
    """
    High-level keyword search that combines query processing with BM25.

    Parameters
    ----------
    corpus:
        List of chunk dicts (``chunk_id``, ``doc_id``, ``text``, ``source``).
    bm25_variant:
        BM25 variant: ``"okapi"`` | ``"plus"`` | ``"l"``.
    remove_stopwords:
        Whether to strip stopwords during query processing.
    """

    def __init__(
        self,
        corpus: List[Dict[str, Any]],
        bm25_variant: str = "okapi",
        remove_stopwords: bool = False,
    ) -> None:
        self._processor = QueryProcessor(remove_stopwords=remove_stopwords)
        self._retriever = BM25Retriever(corpus, variant=bm25_variant)

    # ------------------------------------------------------------------

    def search(
        self,
        raw_query: str,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> List[RetrievalResult]:
        """
        Search the corpus with a raw string query.

        Parameters
        ----------
        raw_query:
            User-supplied query text.
        top_k:
            Number of results to return.
        min_score:
            Minimum BM25 score threshold.

        Returns
        -------
        List[RetrievalResult]
            BM25-ranked results.
        """
        processed = self._processor.process(raw_query)
        return self._retriever.retrieve(processed, top_k=top_k, min_score=min_score)

    @property
    def corpus_size(self) -> int:
        return self._retriever.corpus_size
