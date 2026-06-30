"""
policies/answer_policy.py

Threshold-based routing policy: maps a confidence score to an answer,
escalation, or refusal decision.
"""

from __future__ import annotations

import logging
from typing import Optional

from confidence.schemas.confidence_result import Decision

logger = logging.getLogger(__name__)


class AnswerPolicy:
    """
    Maps a confidence score to a :class:`Decision` via configurable thresholds.

    Decision logic::

        confidence >= answer_threshold                 → ANSWER
        escalation_threshold <= confidence < answer_threshold → ESCALATE
        confidence < escalation_threshold (or no escalation) → REFUSE

    Args:
        answer_threshold:     Minimum confidence to return an answer. Default 0.70.
        escalation_threshold: Optional lower bound for escalation band.
                              Must be strictly less than ``answer_threshold``.
                              When ``None``, all sub-threshold scores → REFUSE.
    """

    def __init__(
        self,
        answer_threshold: float = 0.70,
        escalation_threshold: Optional[float] = None,
    ) -> None:
        if not 0.0 <= answer_threshold <= 1.0:
            raise ValueError(
                f"answer_threshold must be in [0, 1], got {answer_threshold}"
            )
        if escalation_threshold is not None:
            if not 0.0 <= escalation_threshold <= 1.0:
                raise ValueError(
                    f"escalation_threshold must be in [0, 1], "
                    f"got {escalation_threshold}"
                )
            if escalation_threshold >= answer_threshold:
                raise ValueError(
                    "escalation_threshold must be strictly less than "
                    f"answer_threshold ({answer_threshold}), "
                    f"got {escalation_threshold}"
                )

        self.answer_threshold = answer_threshold
        self.escalation_threshold = escalation_threshold

    def decide(self, confidence: float) -> Decision:
        """
        Apply the policy to a confidence score.

        Args:
            confidence: Composite confidence score in [0, 1].

        Returns:
            :class:`Decision` enum value.
        """
        if confidence >= self.answer_threshold:
            decision = Decision.ANSWER
        elif (
            self.escalation_threshold is not None
            and confidence >= self.escalation_threshold
        ):
            decision = Decision.ESCALATE
        else:
            decision = Decision.REFUSE

        logger.debug(
            "AnswerPolicy.decide | confidence=%.4f threshold=%.2f "
            "escalation=%s → %s",
            confidence,
            self.answer_threshold,
            self.escalation_threshold,
            decision.value,
        )
        return decision
