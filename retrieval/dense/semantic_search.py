"""
semantic_search.py
------------------
High-level semantic search façade over :class:`VectorRetriever`.

Accepts raw query strings, runs them through :class:`QueryProcessor`
and optional expansion, embeds the result, and returns ranked results.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from retrieval.dense.vector_retriever import BaseEmbedder, VectorRetriever
from retrieval.query.query_expansion import BaseQueryExpander
from retrieval.query.query_processor import QueryProcessor
from retrieval.schemas.retrieval_result import RetrievalResult

logger = logging.getLogger(__name__)


class SemanticSearch:
    """
    Combines query processing, optional expansion, and vector retrieval.

    Parameters
    ----------
    retriever:
        Configured :class:`VectorRetriever` instance.
    expander:
        Optional :class:`BaseQueryExpander` to augment queries.
    remove_stopwords:
        Whether the :class:`QueryProcessor` should strip stopwords.
    """

    def __init__(
        self,
        retriever: VectorRetriever,
        expander: Optional[BaseQueryExpander] = None,
        remove_stopwords: bool = False,
    ) -> None:
        self._retriever = retriever
        self._expander = expander
        self._processor = QueryProcessor(remove_stopwords=remove_stopwords)

    # ------------------------------------------------------------------

    def search(self, raw_query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        Run semantic search for *raw_query*.

        Parameters
        ----------
        raw_query:
            User-supplied query text.
        top_k:
            Number of results to return.

        Returns
        -------
        List[RetrievalResult]
            Results ranked by vector similarity.
        """
        processed = self._processor.process(raw_query)

        if self._expander is not None:
            processed = self._expander.expand(processed)
            logger.debug(
                "Expanded query: '%s' + %s", processed.normalised, processed.expanded_terms
            )

        return self._retriever.retrieve(processed, top_k=top_k)
