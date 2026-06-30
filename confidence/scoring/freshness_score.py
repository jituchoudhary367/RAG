"""
scoring/freshness_score.py

Scores evidence recency using exponential time-decay.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from confidence.schemas.confidence_result import EvidenceItem

logger = logging.getLogger(__name__)

_DEFAULT_HALF_LIFE_DAYS = 180   # score halves every ~6 months
_DEFAULT_MISSING_DATE_SCORE = 0.50  # neutral fallback when date unknown


class FreshnessScorer:
    """
    Computes an aggregate freshness score for a set of evidence items.

    Each chunk's freshness is modelled with exponential decay::

        freshness_i = exp(-λ · age_days_i)

    where λ = ln(2) / half_life_days, so the score halves at
    ``half_life_days`` and approaches 1.0 for very recent content.

    Chunks with no ``published_at`` date receive ``missing_date_score``.

    Args:
        half_life_days:      Days until freshness decays to 0.5.
        missing_date_score:  Fallback score for undated evidence.
        reference_time:      Override the current UTC time (useful in tests).
    """

    def __init__(
        self,
        half_life_days: float = _DEFAULT_HALF_LIFE_DAYS,
        missing_date_score: float = _DEFAULT_MISSING_DATE_SCORE,
        reference_time: Optional[datetime] = None,
    ) -> None:
        if half_life_days <= 0:
            raise ValueError(f"half_life_days must be > 0, got {half_life_days}")
        if not 0.0 <= missing_date_score <= 1.0:
            raise ValueError(
                f"missing_date_score must be in [0, 1], got {missing_date_score}"
            )
        self.decay_lambda = math.log(2) / half_life_days
        self.missing_date_score = missing_date_score
        self.reference_time = reference_time

    def compute(self, evidence: list[EvidenceItem]) -> float:
        """
        Compute the mean freshness score across all evidence items.

        Args:
            evidence: Non-empty list of evidence items.

        Returns:
            Freshness score in [0, 1].

        Raises:
            ValueError: If *evidence* is empty.
        """
        if not evidence:
            raise ValueError("evidence list must not be empty")

        now = self.reference_time or datetime.now(tz=timezone.utc)
        chunk_scores: list[float] = [self._score_item(e, now) for e in evidence]

        mean_freshness = float(np.mean(chunk_scores))
        mean_freshness = float(np.clip(mean_freshness, 0.0, 1.0))

        logger.debug(
            "FreshnessScorer | items=%d mean_freshness=%.4f (λ=%.6f)",
            len(evidence),
            mean_freshness,
            self.decay_lambda,
        )
        return mean_freshness

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_item(self, item: EvidenceItem, now: datetime) -> float:
        if not item.published_at:
            return self.missing_date_score

        try:
            published = datetime.fromisoformat(item.published_at)
            # Ensure timezone-aware for correct subtraction
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            age_days = max((now - published).total_seconds() / 86_400, 0.0)
            return math.exp(-self.decay_lambda * age_days)
        except ValueError:
            logger.warning(
                "FreshnessScorer: unparseable published_at %r for chunk %s; "
                "using missing_date_score",
                item.published_at,
                item.chunk_id,
            )
            return self.missing_date_score
