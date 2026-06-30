"""
scoring/relevance_scorer.py

Combines retrieval scores and rerank scores into a single relevance signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from reranking.scoring.score_normalizer import NormalisationStrategy, normalise_scores

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoredChunk:
    """Holds all score components for a single chunk."""

    chunk_id: str
    retrieval_score: float
    rerank_score_raw: float
    rerank_score_normalised: float
    combined_score: float


class RelevanceScorer:
    """
    Merges retrieval-stage scores with cross-encoder rerank scores.

    The combined score is a weighted linear interpolation:

        combined = α * retrieval_score + (1 - α) * rerank_score_normalised

    Setting ``retrieval_weight=0.0`` (default) makes the final ranking
    determined entirely by the reranker, which is the recommended production
    default when using a powerful cross-encoder.

    Args:
        retrieval_weight:      Weight given to the retrieval score (0–1).
        norm_strategy:         How to normalise raw reranker scores.
    """

    def __init__(
        self,
        retrieval_weight: float = 0.0,
        norm_strategy: NormalisationStrategy = NormalisationStrategy.MIN_MAX,
    ) -> None:
        if not 0.0 <= retrieval_weight <= 1.0:
            raise ValueError(
                f"retrieval_weight must be in [0, 1], got {retrieval_weight}"
            )
        self.retrieval_weight = retrieval_weight
        self.rerank_weight = 1.0 - retrieval_weight
        self.norm_strategy = norm_strategy

    def score(
        self,
        chunk_ids: list[str],
        retrieval_scores: list[float],
        rerank_scores_raw: list[float],
    ) -> list[ScoredChunk]:
        """
        Compute per-chunk combined relevance scores.

        Args:
            chunk_ids:          Ordered list of chunk identifiers.
            retrieval_scores:   Retrieval scores (already in [0, 1]).
            rerank_scores_raw:  Raw scores from the cross-encoder.

        Returns:
            List of :class:`ScoredChunk` instances, **unsorted** — ordering
            is the caller's responsibility (see :mod:`filters.topk_selector`).

        Raises:
            ValueError: If input lists differ in length or are empty.
        """
        n = len(chunk_ids)
        if n == 0:
            raise ValueError("chunk_ids must not be empty")
        if len(retrieval_scores) != n or len(rerank_scores_raw) != n:
            raise ValueError(
                "chunk_ids, retrieval_scores, and rerank_scores_raw must have "
                f"the same length (got {n}, {len(retrieval_scores)}, "
                f"{len(rerank_scores_raw)})"
            )

        rerank_norm = normalise_scores(rerank_scores_raw, self.norm_strategy)

        scored: list[ScoredChunk] = []
        for chunk_id, r_score, rr_raw, rr_norm in zip(
            chunk_ids, retrieval_scores, rerank_scores_raw, rerank_norm
        ):
            combined = (
                self.retrieval_weight * r_score + self.rerank_weight * rr_norm
            )
            scored.append(
                ScoredChunk(
                    chunk_id=chunk_id,
                    retrieval_score=r_score,
                    rerank_score_raw=rr_raw,
                    rerank_score_normalised=rr_norm,
                    combined_score=combined,
                )
            )

        logger.debug(
            "Scored %d chunks | retrieval_weight=%.2f rerank_weight=%.2f",
            n,
            self.retrieval_weight,
            self.rerank_weight,
        )
        return scored
