"""
rank_merger.py
--------------
Unified merger that dispatches to either :class:`ReciprocaRankFusion`
or :class:`WeightedFusion` based on runtime configuration.

This is the single entry point for the fusion stage of the pipeline.
"""

from __future__ import annotations

import logging
from typing import List, Literal

from retrieval.fusion.rrf import ReciprocaRankFusion
from retrieval.fusion.weighted_fusion import WeightedFusion
from retrieval.schemas.retrieval_result import RetrievalResult

logger = logging.getLogger(__name__)

FusionMethod = Literal["rrf", "weighted"]


class RankMerger:
    """
    Strategy-pattern wrapper around available fusion algorithms.

    Parameters
    ----------
    method:
        ``"rrf"`` (Reciprocal Rank Fusion) or ``"weighted"`` (linear blend).
    top_k:
        Number of results to return after fusion.
    rrf_k:
        RRF smoothing constant (only used when method is ``"rrf"``).
    alpha:
        BM25 weight (only used when method is ``"weighted"``).
    """

    def __init__(
        self,
        method: FusionMethod = "rrf",
        top_k: int = 10,
        rrf_k: int = 60,
        alpha: float = 0.5,
    ) -> None:
        self.method: FusionMethod = method
        self.top_k = top_k

        if method == "rrf":
            self._strategy: ReciprocaRankFusion | WeightedFusion = ReciprocaRankFusion(
                k=rrf_k, top_k=top_k
            )
        elif method == "weighted":
            self._strategy = WeightedFusion(alpha=alpha, top_k=top_k)
        else:
            raise ValueError(f"Unknown fusion method '{method}'. Choose 'rrf' or 'weighted'.")

        logger.info("RankMerger initialised with method='%s', top_k=%d.", method, top_k)

    # ------------------------------------------------------------------

    def merge(
        self,
        bm25_results: List[RetrievalResult],
        vector_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Fuse sparse and dense ranked lists using the configured strategy.

        Parameters
        ----------
        bm25_results:
            Results from BM25 retriever.
        vector_results:
            Results from vector retriever.

        Returns
        -------
        List[RetrievalResult]
            Merged results sorted by descending final score.
        """
        if not bm25_results and not vector_results:
            logger.warning("Both retrieval lists are empty; returning [].")
            return []

        return self._strategy.fuse(bm25_results, vector_results)
