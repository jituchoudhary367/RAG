"""
answer_relevancy.py
-------------------
Answer Relevancy measures how well the generated answer addresses the
user's query — independent of faithfulness.

LLM-based scorer (recommended)
    The LLM is asked to generate N reverse questions from the answer and
    then the cosine similarity between their embeddings and the original
    query embedding is used as the relevancy score.

Embedding-based scorer (lightweight)
    Directly embeds query and answer, returns cosine similarity.
    Requires sentence-transformers.

Keyword overlap fallback
    Token F1 between query and answer. Dependency-free.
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


class BaseAnswerRelevancyEvaluator(ABC):
    @abstractmethod
    def score(self, query: str, answer: str) -> float:
        """Return answer relevancy in [0, 1]."""

    def score_batch(self, queries: List[str], answers: List[str]) -> List[float]:
        if len(queries) != len(answers):
            raise ValueError("queries and answers must have the same length.")
        return [self.score(q, a) for q, a in zip(queries, answers)]


# ---------------------------------------------------------------------------
# Embedding cosine similarity scorer
# ---------------------------------------------------------------------------


class EmbeddingAnswerRelevancyEvaluator(BaseAnswerRelevancyEvaluator):
    """
    Cosine similarity between query embedding and answer embedding.

    Parameters
    ----------
    model_name:
        Sentence Transformers model (default ``"all-MiniLM-L6-v2"``).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError("pip install sentence-transformers") from exc

        self._model = SentenceTransformer(model_name)
        logger.info("EmbeddingAnswerRelevancy: loaded '%s'.", model_name)

    def score(self, query: str, answer: str) -> float:
        if not query.strip() or not answer.strip():
            return 0.0
        vecs = self._model.encode([query, answer], convert_to_numpy=True, normalize_embeddings=True)
        return float(np.clip(float(np.dot(vecs[0], vecs[1])), 0.0, 1.0))

    def score_batch(self, queries: List[str], answers: List[str]) -> List[float]:
        if len(queries) != len(answers):
            raise ValueError("queries and answers must have the same length.")
        texts = queries + answers
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        q_vecs, a_vecs = vecs[: len(queries)], vecs[len(queries) :]
        sims = np.clip(np.einsum("ij,ij->i", q_vecs, a_vecs), 0.0, 1.0)
        return sims.tolist()


# ---------------------------------------------------------------------------
# LLM reverse-question scorer
# ---------------------------------------------------------------------------


_SYSTEM_REVERSE = """Given an answer, generate {n} questions that the answer could be answering.
Respond ONLY with a JSON array of question strings.
Example: ["What is X?", "How does Y work?"]
"""


class LLMAnswerRelevancyEvaluator(BaseAnswerRelevancyEvaluator):
    """
    Reverse-question cosine similarity (Ragas-style).

    Generates N questions from the answer, embeds them alongside the
    original query, and returns the mean cosine similarity.

    Parameters
    ----------
    model:
        Anthropic model for question generation.
    embed_model:
        Sentence Transformers model for embedding.
    n_questions:
        Number of reverse questions to generate.
    api_key:
        Falls back to ``ANTHROPIC_API_KEY`` env var.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        embed_model: str = "all-MiniLM-L6-v2",
        n_questions: int = 3,
        api_key: Optional[str] = None,
    ) -> None:
        import anthropic  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ["ANTHROPIC_API_KEY"]
        )
        self._model = model
        self._embedder = SentenceTransformer(embed_model)
        self.n_questions = n_questions

    def score(self, query: str, answer: str) -> float:
        if not answer.strip():
            return 0.0

        questions = self._generate_questions(answer)
        if not questions:
            return 0.0

        texts = [query] + questions
        vecs = self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        q_vec = vecs[0]
        q_vecs = vecs[1:]
        sims = np.clip(np.dot(q_vecs, q_vec), 0.0, 1.0)
        return round(float(sims.mean()), 4)

    def _generate_questions(self, answer: str) -> List[str]:
        import json

        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=512,
                temperature=0.3,
                system=_SYSTEM_REVERSE.format(n=self.n_questions),
                messages=[{"role": "user", "content": answer}],
            )
            raw = resp.content[0].text.strip()
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(raw)
        except Exception as exc:
            logger.error("LLMAnswerRelevancy: question generation failed: %s", exc)
            return []


# ---------------------------------------------------------------------------
# Keyword overlap fallback
# ---------------------------------------------------------------------------


class KeywordAnswerRelevancyEvaluator(BaseAnswerRelevancyEvaluator):
    """Token overlap F1 between query and answer. Dependency-free."""

    def score(self, query: str, answer: str) -> float:
        def tok(t: str) -> set:
            return set(re.findall(r"\b\w+\b", t.lower()))

        qt, at = tok(query), tok(answer)
        if not qt or not at:
            return 0.0
        precision = len(qt & at) / len(at)
        recall = len(qt & at) / len(qt)
        if precision + recall == 0:
            return 0.0
        return round(2 * precision * recall / (precision + recall), 4)
