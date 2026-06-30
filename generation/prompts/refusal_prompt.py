"""
refusal_prompt.py
-----------------
Canonical refusal phrase and helpers for detecting / constructing refusal
responses without calling the LLM.

Used by:
  - parsers (detect refusal in model output)
  - pipeline (short-circuit when context is empty)
  - response builder (produce a typed refusal AnswerResponse)
"""

from __future__ import annotations

from generation.schemas.answer_response import AnswerResponse, GenerationStatus

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFUSAL_PHRASE: str = "I don't know based on the provided documents."

_REFUSAL_MARKERS: tuple[str, ...] = (
    "i don't know based on the provided documents",
    "i do not know based on the provided documents",
    "cannot be found in the provided context",
    "not present in the provided documents",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_refusal(text: str) -> bool:
    """Return True if *text* contains a known refusal marker."""
    lower = text.lower()
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def build_refusal_response(
    reason: str = "Answer not found in the provided context.",
    model_id: str | None = None,
    latency_ms: float | None = None,
) -> AnswerResponse:
    """
    Construct a typed :class:`AnswerResponse` representing a refusal.

    Parameters
    ----------
    reason:
        Internal reason string (not shown to end users).
    model_id:
        LLM model that produced the refusal (or None for pre-LLM refusals).
    latency_ms:
        Pipeline latency in milliseconds.
    """
    return AnswerResponse(
        answer=REFUSAL_PHRASE,
        citations=[],
        confidence=0.0,
        status=GenerationStatus.REFUSAL,
        model_id=model_id,
        latency_ms=latency_ms,
        metadata={"reason": reason},
    )
