"""
candidate_selector.py
---------------------
Post-fusion candidate selection and optional cross-encoder reranking.

Two modes:
1. ``score_threshold`` – hard filter; discard results below a minimum score.
2. ``cross_encoder``   – score all candidates with a cross-encoder and rerank.

Cross-encoder reranking typically improves precision at the expense of
latency; use it only when top-K is small (≤ 20 candidates).
"""

from __future__ import annotations

import logging
from typing import List, Optional

from retrieval.schemas.retrieval_result import RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Candidate selector
# ---------------------------------------------------------------------------


class CandidateSelector:
    """
    Selects and optionally reranks fused retrieval candidates.

    Parameters
    ----------
    top_k:
        Final number of results to return.
    score_threshold:
        Hard lower bound on ``final_score``; results below this are dropped
        before reranking.
    cross_encoder_model:
        HuggingFace cross-encoder model name.  When set, candidates are
        reranked using the cross-encoder score.  Requires
        ``sentence-transformers``.
    batch_size:
        Cross-encoder inference batch size.
    """

    def __init__(
        self,
        top_k: int = 5,
        score_threshold: float = 0.0,
        cross_encoder_model: Optional[str] = None,
        batch_size: int = 16,
    ) -> None:
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.batch_size = batch_size
        self._cross_encoder = self._load_cross_encoder(cross_encoder_model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(
        self,
        candidates: List[RetrievalResult],
        query: str,
    ) -> List[RetrievalResult]:
        """
        Filter, optionally rerank, and return the top-K candidates.

        Parameters
        ----------
        candidates:
            Fused retrieval results sorted by descending fusion score.
        query:
            The original (or normalised) query string used for cross-encoder
            scoring when the cross-encoder is enabled.

        Returns
        -------
        List[RetrievalResult]
            The final top-K results.
        """
        # 1. Score threshold filter
        if self.score_threshold > 0.0:
            before = len(candidates)
            candidates = [c for c in candidates if (c.final_score or 0.0) >= self.score_threshold]
            logger.debug(
                "Score threshold %.3f removed %d candidates.",
                self.score_threshold,
                before - len(candidates),
            )

        if not candidates:
            return []

        # 2. Cross-encoder reranking (optional)
        if self._cross_encoder is not None:
            candidates = self._rerank(candidates, query)

        # 3. Return top_k
        return candidates[: self.top_k]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _rerank(self, candidates: List[RetrievalResult], query: str) -> List[RetrievalResult]:
        """Score all candidates with the cross-encoder and sort descending."""
        pairs = [[query, c.text] for c in candidates]
        scores = self._cross_encoder.predict(  # type: ignore[union-attr]
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        for result, score in zip(candidates, scores):
            result.final_score = float(score)
            result.retrieval_source = RetrievalSource.RERANKED

        candidates.sort(key=lambda r: r.final_score or 0.0, reverse=True)
        logger.debug("Cross-encoder reranked %d candidates.", len(candidates))
        return candidates

    @staticmethod
    def _load_cross_encoder(model_name: Optional[str]):
        if model_name is None:
            return None
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            ce = CrossEncoder(model_name)
            logger.info("Loaded cross-encoder '%s'.", model_name)
            return ce
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required for cross-encoder reranking: "
                "pip install sentence-transformers"
            ) from exc
