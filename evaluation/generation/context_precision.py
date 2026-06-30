"""
context_precision.py
--------------------
Context Precision measures what fraction of the retrieved context
chunks are actually relevant to the query (signal-to-noise ratio).

    ContextPrecision@K = |{c_i : c_i is relevant, i ≤ K}| / K

LLM-based (recommended)
    A judge LLM classifies each chunk as relevant or not to the query.

Embedding-based (lightweight)
    Cosine similarity between query embedding and each chunk embedding;
    chunks above a threshold are counted as relevant.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract
# ---------------------------------------------------------------------------


class BaseContextPrecisionEvaluator(ABC):
    @abstractmethod
    def score(self, query: str, context_chunks: List[str]) -> float:
        """Return context precision in [0, 1]."""

    def score_batch(
        self,
        queries: List[str],
        context_chunks_list: List[List[str]],
    ) -> List[float]:
        if len(queries) != len(context_chunks_list):
            raise ValueError("Lengths must match.")
        return [self.score(q, c) for q, c in zip(queries, context_chunks_list)]


# ---------------------------------------------------------------------------
# LLM-based
# ---------------------------------------------------------------------------


_SYSTEM_PRECISION = """You are a relevance evaluator.
Given a query and a list of context chunks (indexed from 0), decide which
chunks are relevant to answering the query.

Respond ONLY with a JSON array of booleans, one per chunk.
Example for 3 chunks: [true, false, true]
"""


class LLMContextPrecisionEvaluator(BaseContextPrecisionEvaluator):
    """
    LLM judge that classifies each retrieved chunk as relevant / not relevant.

    Parameters
    ----------
    model:
        Anthropic model string.
    api_key:
        Falls back to ``ANTHROPIC_API_KEY`` env var.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
    ) -> None:
        import anthropic  # type: ignore

        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ["ANTHROPIC_API_KEY"]
        )
        self._model = model

    def score(self, query: str, context_chunks: List[str]) -> float:
        if not context_chunks:
            return 0.0

        numbered = "

".join(
            f"[{i}] {chunk.strip()}" for i, chunk in enumerate(context_chunks)
        )
        user_msg = f"Query: {query}

Chunks:
{numbered}"

        try:
            import json

            resp = self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                system=_SYSTEM_PRECISION,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = resp.content[0].text.strip()
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            relevance = json.loads(raw)
            if not isinstance(relevance, list):
                return 0.0
            n_relevant = sum(1 for v in relevance[: len(context_chunks)] if v is True)
            return round(n_relevant / len(context_chunks), 4)
        except Exception as exc:
            logger.error("LLMContextPrecision failed: %s", exc)
            return 0.0


# ---------------------------------------------------------------------------
# Embedding-based
# ---------------------------------------------------------------------------


class EmbeddingContextPrecisionEvaluator(BaseContextPrecisionEvaluator):
    """
    Classifies chunks as relevant when cosine sim with query >= threshold.

    Parameters
    ----------
    model_name:
        Sentence Transformers model.
    threshold:
        Cosine similarity cut-off for relevance (default 0.4).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.4,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)
        self.threshold = threshold

    def score(self, query: str, context_chunks: List[str]) -> float:
        if not context_chunks:
            return 0.0

        texts = [query] + context_chunks
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        q_vec = vecs[0]
        c_vecs = vecs[1:]
        sims = np.clip(np.dot(c_vecs, q_vec), 0.0, 1.0)
        n_relevant = int((sims >= self.threshold).sum())
        return round(n_relevant / len(context_chunks), 4)
