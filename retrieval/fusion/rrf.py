"""
rrf.py
------
Reciprocal Rank Fusion (RRF) implementation.

RRF merges ranked lists from heterogeneous retrievers without requiring
score normalisation.  For each document across all lists:

    RRF(d) = Σ  1 / (k + rank_i(d))
              i

where ``rank_i(d)`` is the 1-based rank of document *d* in list *i*, and
``k`` is a smoothing constant (default 60, as in the original paper).

Reference
---------
Cormack et al. (2009) – "Reciprocal Rank Fusion outperforms Condorcet
and individual Rank Learning Methods".
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from retrieval.schemas.retrieval_result import RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


class ReciprocaRankFusion:
    """
    Merge BM25 and vector ranked lists using Reciprocal Rank Fusion.

    Parameters
    ----------
    k:
        RRF smoothing constant (default 60).
    top_k:
        Maximum number of results to return after fusion.
    """

    def __init__(self, k: int = 60, top_k: int = 10) -> None:
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        self.k = k
        self.top_k = top_k

    # ------------------------------------------------------------------

    def fuse(
        self,
        bm25_results: List[RetrievalResult],
        vector_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Fuse two ranked lists using RRF.

        Parameters
        ----------
        bm25_results:
            BM25-ranked results (position in list implies rank).
        vector_results:
            Vector-ranked results (position in list implies rank).

        Returns
        -------
        List[RetrievalResult]
            Fused results sorted by descending RRF score, capped at *top_k*.
        """
        rrf_scores: Dict[str, float] = {}
        registry: Dict[str, RetrievalResult] = {}

        # Accumulate RRF scores from BM25 list
        for rank, result in enumerate(bm25_results, start=1):
            cid = result.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.k + rank)
            if cid not in registry:
                registry[cid] = result.model_copy(deep=True)
            registry[cid].bm25_rank = rank
            registry[cid].bm25_score = result.bm25_score

        # Accumulate RRF scores from vector list
        for rank, result in enumerate(vector_results, start=1):
            cid = result.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.k + rank)
            if cid not in registry:
                registry[cid] = result.model_copy(deep=True)
            registry[cid].vector_rank = rank
            registry[cid].vector_score = result.vector_score

        # Sort by RRF score descending, annotate final scores
        sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
        fused: List[RetrievalResult] = []
        for cid in sorted_ids[: self.top_k]:
            r = registry[cid]
            r.rrf_score = rrf_scores[cid]
            r.final_score = rrf_scores[cid]
            r.retrieval_source = RetrievalSource.HYBRID
            fused.append(r)

        logger.debug(
            "RRF fused %d BM25 + %d vector → %d results (k=%d).",
            len(bm25_results),
            len(vector_results),
            len(fused),
            self.k,
        )
        return fused
