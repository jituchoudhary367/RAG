"""
scoring/source_quality.py

Evaluates the trustworthiness of evidence sources.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from confidence.schemas.confidence_result import EvidenceItem

logger = logging.getLogger(__name__)

# Default trust tiers — operators should override via constructor.
# Higher score = higher trust.
_DEFAULT_TRUST_TIERS: dict[str, float] = {
    "policy_doc": 1.00,
    "legal_doc": 1.00,
    "internal_kb": 0.90,
    "official_guide": 0.85,
    "faq": 0.80,
    "wiki": 0.70,
    "web": 0.55,
    "user_generated": 0.40,
    "unknown": 0.50,
}


class SourceQualityScorer:
    """
    Scores the aggregate quality of evidence sources.

    Quality is derived from:
    * A configurable source-type trust tier map.
    * Source *diversity*: evidence from multiple distinct sources is
      scored higher than the same volume of evidence from one source,
      reducing over-reliance on a single authority.

    Args:
        trust_tiers:        Mapping of source_type → base trust score [0, 1].
                            Missing types fall back to ``default_trust``.
        default_trust:      Fallback trust score for unlisted source types.
        diversity_weight:   How much source diversity influences the final
                            score (0 = ignore diversity, 1 = full influence).
    """

    def __init__(
        self,
        trust_tiers: Optional[dict[str, float]] = None,
        default_trust: float = 0.50,
        diversity_weight: float = 0.20,
    ) -> None:
        if not 0.0 <= default_trust <= 1.0:
            raise ValueError(f"default_trust must be in [0, 1], got {default_trust}")
        if not 0.0 <= diversity_weight <= 1.0:
            raise ValueError(f"diversity_weight must be in [0, 1], got {diversity_weight}")

        self.trust_tiers = trust_tiers or _DEFAULT_TRUST_TIERS
        self.default_trust = default_trust
        self.diversity_weight = diversity_weight

    def compute(self, evidence: list[EvidenceItem]) -> float:
        """
        Compute a composite source quality score.

        Args:
            evidence: Non-empty list of evidence items.

        Returns:
            Source quality score in [0, 1].

        Raises:
            ValueError: If *evidence* is empty.
        """
        if not evidence:
            raise ValueError("evidence list must not be empty")

        trust_scores = np.array(
            [self._trust(e.source_type) for e in evidence], dtype=float
        )
        mean_trust = float(trust_scores.mean())

        # Diversity: ratio of unique sources to total chunks, capped at 1.
        unique_sources = len({e.source for e in evidence if e.source})
        diversity = min(unique_sources / len(evidence), 1.0)

        quality = (
            (1.0 - self.diversity_weight) * mean_trust
            + self.diversity_weight * diversity
        )
        quality = float(np.clip(quality, 0.0, 1.0))

        logger.debug(
            "SourceQualityScorer | mean_trust=%.4f diversity=%.4f quality=%.4f",
            mean_trust,
            diversity,
            quality,
        )
        return quality

    def _trust(self, source_type: Optional[str]) -> float:
        if not source_type:
            return self.default_trust
        return self.trust_tiers.get(source_type.lower(), self.default_trust)
