"""
faithfulness.py
---------------
Faithfulness measures whether every claim in the generated answer is
grounded in the provided context (no hallucinations).

Two modes
---------
LLM-based (recommended for production)
    Calls an LLM as judge.  For each atomic claim extracted from the answer
    the judge decides: supported / not supported / partially supported.
    Faithfulness = supported_claims / total_claims

Lexical fallback (no API key)
    Token-overlap F1 between the answer and the concatenated context.
    Less accurate but dependency-free.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract
# ---------------------------------------------------------------------------


class BaseFaithfulnessEvaluator(ABC):
    @abstractmethod
    def score(self, answer: str, context_chunks: List[str]) -> float:
        """Return faithfulness in [0, 1]."""

    def score_batch(
        self,
        answers: List[str],
        context_chunks_list: List[List[str]],
    ) -> List[float]:
        if len(answers) != len(context_chunks_list):
            raise ValueError("answers and context_chunks_list must have the same length.")
        return [self.score(a, c) for a, c in zip(answers, context_chunks_list)]


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------


_SYSTEM_JUDGE = """You are a strict faithfulness evaluator for a RAG system.
Given an answer and the source context, extract each atomic factual claim
from the answer and determine if it is fully supported by the context.

Respond ONLY with a JSON object:
{"claims": ["claim1", "claim2", ...], "supported": [true, false, ...]}

Rules:
- "supported" array must be the same length as "claims".
- A claim is supported ONLY if the context explicitly states or directly implies it.
- Do not use external knowledge.
"""

_USER_TEMPLATE = """## Context
{context}

## Answer
{answer}
"""


class LLMFaithfulnessEvaluator(BaseFaithfulnessEvaluator):
    """
    LLM-as-judge faithfulness using the Anthropic API.

    Parameters
    ----------
    model:
        Anthropic model string.
    api_key:
        Falls back to ``ANTHROPIC_API_KEY`` env var.
    max_context_chars:
        Truncate combined context to this length before sending.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        max_context_chars: int = 6_000,
    ) -> None:
        try:
            import anthropic  # type: ignore
        except ImportError as exc:
            raise ImportError("pip install anthropic") from exc

        self._client = __import__("anthropic").Anthropic(
            api_key=api_key or os.environ["ANTHROPIC_API_KEY"]
        )
        self._model = model
        self._max_context_chars = max_context_chars

    def score(self, answer: str, context_chunks: List[str]) -> float:
        if not answer.strip() or not context_chunks:
            return 0.0

        context = "

".join(context_chunks)[: self._max_context_chars]
        user_msg = _USER_TEMPLATE.format(context=context, answer=answer)

        try:
            import json

            resp = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                temperature=0.0,
                system=_SYSTEM_JUDGE,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = resp.content[0].text.strip()
            data = json.loads(re.sub(r"```(?:json)?|```", "", raw).strip())
            claims = data.get("claims", [])
            supported = data.get("supported", [])
            if not claims:
                return 0.0
            n_supported = sum(1 for s in supported if s is True)
            return round(n_supported / len(claims), 4)
        except Exception as exc:
            logger.error("LLMFaithfulnessEvaluator failed: %s", exc)
            return 0.0


# ---------------------------------------------------------------------------
# Lexical fallback
# ---------------------------------------------------------------------------


class LexicalFaithfulnessEvaluator(BaseFaithfulnessEvaluator):
    """
    Token-overlap F1 between answer and concatenated context.

    This is a fast, dependency-free approximation.  Use
    :class:`LLMFaithfulnessEvaluator` for production evaluation.
    """

    def score(self, answer: str, context_chunks: List[str]) -> float:
        if not answer.strip() or not context_chunks:
            return 0.0

        def tokenise(text: str) -> set:
            return set(re.findall(r"\b\w+\b", text.lower()))

        answer_tokens = tokenise(answer)
        context_tokens = tokenise(" ".join(context_chunks))

        if not answer_tokens:
            return 0.0

        precision = len(answer_tokens & context_tokens) / len(answer_tokens)
        recall = len(answer_tokens & context_tokens) / max(len(context_tokens), 1)
        if precision + recall == 0:
            return 0.0
        return round(2 * precision * recall / (precision + recall), 4)
