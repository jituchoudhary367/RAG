"""
policies/refusal_policy.py

Defines refusal and escalation behaviour when confidence is insufficient.
"""

from __future__ import annotations

import logging
from typing import Optional

from confidence.schemas.confidence_result import Decision

logger = logging.getLogger(__name__)

_DEFAULT_REFUSAL_MESSAGE = (
    "I couldn't find enough evidence in the provided documents to answer reliably."
)
_DEFAULT_ESCALATION_MESSAGE = (
    "This query requires human review. The available evidence was insufficient "
    "to generate a reliable automated response."
)


class RefusalPolicy:
    """
    Produces the refusal or escalation response when confidence is too low.

    Args:
        refusal_message:    Message returned to the user on a hard refusal.
        escalation_message: Message returned when the query is escalated for
                            human review.
        log_refusals:       Whether to log refusal events at WARNING level.
    """

    def __init__(
        self,
        refusal_message: str = _DEFAULT_REFUSAL_MESSAGE,
        escalation_message: str = _DEFAULT_ESCALATION_MESSAGE,
        log_refusals: bool = True,
    ) -> None:
        if not refusal_message.strip():
            raise ValueError("refusal_message must not be blank")
        if not escalation_message.strip():
            raise ValueError("escalation_message must not be blank")

        self.refusal_message = refusal_message
        self.escalation_message = escalation_message
        self.log_refusals = log_refusals

    def get_message(self, decision: Decision, query: str) -> Optional[str]:
        """
        Return the appropriate message for a non-answer decision.

        Args:
            decision: The policy decision (REFUSE or ESCALATE).
            query:    The original user query (used for logging).

        Returns:
            Message string for REFUSE/ESCALATE, or ``None`` for ANSWER.
        """
        if decision == Decision.ANSWER:
            return None

        if decision == Decision.REFUSE:
            message = self.refusal_message
        else:  # ESCALATE
            message = self.escalation_message

        if self.log_refusals:
            logger.warning(
                "RefusalPolicy: %s | query=%r",
                decision.value.upper(),
                query[:120],
            )

        return message
