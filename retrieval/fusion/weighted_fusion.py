"""
weighted_fusion.py
------------------
Weighted linear fusion of BM25 and vector scores.

    FinalScore = alpha * norm(BM25Score) + (1 - alpha) * VectorScore

Both score lists are min-max normalised independently before blending.
Vector scores are assumed to be cosine similarities in [0, 1]; BM25 scores
are unbounded and are always normalised.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

# pyrefly: ignore [missing-import]
from retrieval.schemas.retrieval_result import RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


class WeightedFusion:
    """
    Linear score fusion with configurable BM25 / vector weights.

    Parameters
    ----------
    alpha:
        Weight assigned to BM25 (0-1).  Vector weight = ``1 - alpha``.
    top_k:
        Number of results to return after fusion.
    normalise_bm25:
        Min-max normalise BM25 scores before blending (recommended).
    normalise_vector:
        Min-max normalise vector scores before blending.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        top_k: int = 10,
        normalise_bm25: bool = True,
        normalise_vector: bool = False,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1].")
        self.alpha = alpha
        self.top_k = top_k
        self.normalise_bm25 = normalise_bm25
        self.normalise_vector = normalise_vector

    # ------------------------------------------------------------------

    def fuse(
        self,
        bm25_results: List[RetrievalResult],
        vector_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Fuse two scored lists using weighted linear combination.

        Parameters
        ----------
        bm25_results:
            Results from BM25 retriever.
        vector_results:
            Results from vector retriever.

        Returns
        -------
        List[RetrievalResult]
            Fused results sorted by descending final score.
        """
        bm25_map: Dict[str, Tuple[float, RetrievalResult]] = {
            r.chunk_id: (r.bm25_score or 0.0, r) for r in bm25_results
        }
        vec_map: Dict[str, Tuple[float, RetrievalResult]] = {
            r.chunk_id: (r.vector_score or 0.0, r) for r in vector_results
        }

        all_ids = set(bm25_map) | set(vec_map)

        raw_bm25 = {cid: bm25_map[cid][0] if cid in bm25_map else 0.0 for cid in all_ids}
        raw_vec = {cid: vec_map[cid][0] if cid in vec_map else 0.0 for cid in all_ids}

        norm_bm25 = self._normalise(raw_bm25) if self.normalise_bm25 else raw_bm25
        norm_vec = self._normalise(raw_vec) if self.normalise_vector else raw_vec

        fused: List[RetrievalResult] = []
        for cid in all_ids:
            base = (bm25_map[cid][1] if cid in bm25_map else vec_map[cid][1]).model_copy(deep=True)
            final = self.alpha * norm_bm25[cid] + (1.0 - self.alpha) * norm_vec[cid]
            base.bm25_score = raw_bm25[cid] if cid in bm25_map else None
            base.vector_score = raw_vec[cid] if cid in vec_map else None
            base.final_score = final
            base.retrieval_source = RetrievalSource.HYBRID
            fused.append(base)

        fused.sort(key=lambda r: r.final_score or 0.0, reverse=True)
        result = fused[: self.top_k]

        logger.debug(
            "WeightedFusion (alpha=%.2f): %d BM25 + %d vector → %d results.",
            self.alpha,
            len(bm25_results),
            len(vector_results),
            len(result),
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
        """Min-max normalise a dict of scores to [0, 1]."""
        if not scores:
            return {}
        min_s = min(scores.values())
        max_s = max(scores.values())
        denom = max_s - min_s or 1.0
        return {cid: (s - min_s) / denom for cid, s in scores.items()}
