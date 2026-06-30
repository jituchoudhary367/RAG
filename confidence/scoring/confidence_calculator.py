"""
scoring/confidence_calculator.py

Assembles sub-scores into the composite confidence score using the
configurable weighted formula:

    Confidence = w_r * RetrievalScore
               + w_rr * RerankScore
               + w_sq * SourceQuality
               + w_f  * Freshness
"""

from __future__ import annotations

import logging

import numpy as np

from confidence.schemas.confidence_result import (
    ConfidenceWeights,
    EvidenceItem,
    ScoreBreakdown,
)
from confidence.scoring.freshness_score import FreshnessScorer
from confidence.scoring.retrieval_score import RetrievalScoreAggregator
from confidence.scoring.source_quality import SourceQualityScorer

logger = logging.getLogger(__name__)


class ConfidenceCalculator:
    """
    Orchestrates sub-scorers and computes the composite confidence score.

    Args:
        retrieval_aggregator:  Aggregates per-chunk retrieval scores.
        source_quality_scorer: Scores source trustworthiness.
        freshness_scorer:      Scores evidence recency.
    """

    def __init__(
        self,
        retrieval_aggregator: RetrievalScoreAggregator | None = None,
        source_quality_scorer: SourceQualityScorer | None = None,
        freshness_scorer: FreshnessScorer | None = None,
    ) -> None:
        self.retrieval_agg = retrieval_aggregator or RetrievalScoreAggregator()
        self.source_scorer = source_quality_scorer or SourceQualityScorer()
        self.freshness_scorer = freshness_scorer or FreshnessScorer()

    def compute(
        self,
        evidence: list[EvidenceItem],
        weights: ConfidenceWeights,
    ) -> tuple[float, ScoreBreakdown]:
        """
        Calculate the composite confidence score for a set of evidence.

        Args:
            evidence: Non-empty list of evidence items from the reranking stage.
            weights:  Configurable score weights (must sum to 1.0).

        Returns:
            Tuple of (confidence_score, ScoreBreakdown).

        Raises:
            ValueError: If *evidence* is empty.
        """
        if not evidence:
            raise ValueError("evidence list must not be empty")

        retrieval_score = self.retrieval_agg.compute(evidence)
        rerank_score = self._aggregate_rerank(evidence)
        source_quality = self.source_scorer.compute(evidence)
        freshness = self.freshness_scorer.compute(evidence)

        confidence = (
            weights.retrieval * retrieval_score
            + weights.rerank * rerank_score
            + weights.source_quality * source_quality
            + weights.freshness * freshness
        )
        confidence = float(np.clip(confidence, 0.0, 1.0))

        breakdown = ScoreBreakdown(
            retrieval_score=retrieval_score,
            rerank_score=rerank_score,
            source_quality=source_quality,
            freshness=freshness,
        )

        logger.info(
            "ConfidenceCalculator | retrieval=%.4f rerank=%.4f "
            "source_quality=%.4f freshness=%.4f → confidence=%.4f",
            retrieval_score,
            rerank_score,
            source_quality,
            freshness,
            confidence,
        )
        return confidence, breakdown

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_rerank(evidence: list[EvidenceItem]) -> float:
        """
        Weighted average of per-chunk rerank scores, using the rerank score
        itself as the weight so higher-scoring chunks contribute more.
        """
        scores = np.array([e.rerank_score for e in evidence], dtype=float)

        # Weighted mean: higher-ranked chunks influence the aggregate more
        weights = scores / scores.sum() if scores.sum() > 0 else np.ones_like(scores) / len(scores)
        aggregated = float(np.dot(scores, weights))
        return float(np.clip(aggregated, 0.0, 1.0))
