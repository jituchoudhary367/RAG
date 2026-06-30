"""
scoring/retrieval_score.py

Aggregates per-chunk retrieval scores into a single evidence-level score.
"""

from __future__ import annotations

import logging

import numpy as np

from confidence.schemas.confidence_result import EvidenceItem

logger = logging.getLogger(__name__)


class RetrievalScoreAggregator:
    """
    Reduces a list of per-chunk retrieval scores to a single scalar.

    Strategy
    --------
    The top-chunk score dominates (max), tempered by the mean of the
    top-N chunks so that a single high-scoring outlier does not inflate
    confidence when the remaining evidence is weak.

    Formula::

        score = alpha * max_score + (1 - alpha) * mean_top_n

    Args:
        alpha:  Weight for the max score (0–1). Default 0.6.
        top_n:  Number of top chunks included in the mean. Default 3.
    """

    def __init__(self, alpha: float = 0.6, top_n: int = 3) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}")
        self.alpha = alpha
        self.top_n = top_n

    def compute(self, evidence: list[EvidenceItem]) -> float:
        """
        Compute the aggregate retrieval score.

        Args:
            evidence: Non-empty list of evidence items.

        Returns:
            Aggregated retrieval score in [0, 1].

        Raises:
            ValueError: If *evidence* is empty.
        """
        if not evidence:
            raise ValueError("evidence list must not be empty")

        scores = np.array([e.retrieval_score for e in evidence], dtype=float)
        scores_sorted = np.sort(scores)[::-1]

        max_score = float(scores_sorted[0])
        top_n_actual = min(self.top_n, len(scores_sorted))
        mean_top_n = float(scores_sorted[:top_n_actual].mean())

        aggregated = self.alpha * max_score + (1.0 - self.alpha) * mean_top_n
        aggregated = float(np.clip(aggregated, 0.0, 1.0))

        logger.debug(
            "RetrievalScoreAggregator | max=%.4f mean_top_%d=%.4f aggregated=%.4f",
            max_score,
            top_n_actual,
            mean_top_n,
            aggregated,
        )
        return aggregated
