"""
query_expansion.py
------------------
Optional query expansion stage that augments the normalised query
with synonyms or related terms before retrieval.

Currently ships two strategies:
  - ``WordNetExpander``  – pure offline expansion via NLTK WordNet
  - ``LLMExpander``      – calls the Anthropic API to generate HyDE-style
                           hypothetical document embeddings or synonym lists
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import List

from retrieval.schemas.retrieval_result import ProcessedQuery

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseQueryExpander(ABC):
    """Common interface for all query expansion strategies."""

    @abstractmethod
    def expand(self, query: ProcessedQuery) -> ProcessedQuery:
        """
        Mutate *query* in place by appending expanded terms, then return it.
        Implementations must not modify ``query.original`` or ``query.normalised``.
        """


# ---------------------------------------------------------------------------
# WordNet expander (offline, no API calls)
# ---------------------------------------------------------------------------


class WordNetExpander(BaseQueryExpander):
    """
    Adds WordNet synonyms for content-bearing tokens.

    Requires ``nltk`` with the ``wordnet`` and ``omw-1.4`` corpora::

        python -m nltk.downloader wordnet omw-1.4

    Parameters
    ----------
    max_synonyms_per_token:
        Maximum number of synonyms to add per token (default 2).
    """

    def __init__(self, max_synonyms_per_token: int = 2) -> None:
        self.max_synonyms_per_token = max_synonyms_per_token
        self._wn = self._load_wordnet()

    # ------------------------------------------------------------------

    def expand(self, query: ProcessedQuery) -> ProcessedQuery:
        if self._wn is None:
            logger.warning("WordNet unavailable; skipping expansion.")
            return query

        new_terms: List[str] = []
        seen = set(query.tokens)

        for token in query.tokens:
            count = 0
            for synset in self._wn.synsets(token):
                for lemma in synset.lemmas():
                    synonym = lemma.name().replace("_", " ").lower()
                    if synonym not in seen and count < self.max_synonyms_per_token:
                        new_terms.append(synonym)
                        seen.add(synonym)
                        count += 1
                if count >= self.max_synonyms_per_token:
                    break

        query.expanded_terms = new_terms
        logger.debug("WordNet expansion: added %d terms", len(new_terms))
        return query

    # ------------------------------------------------------------------

    @staticmethod
    def _load_wordnet():
        try:
            from nltk.corpus import wordnet as wn  # type: ignore

            _ = wn.synsets("test")  # trigger lazy load to validate corpus is present
            return wn
        except Exception as exc:  # pragma: no cover
            logger.warning("WordNet not available (%s).", exc)
            return None


# ---------------------------------------------------------------------------
# LLM-based expander (HyDE / synonym generation)
# ---------------------------------------------------------------------------


class LLMExpander(BaseQueryExpander):
    """
    Uses the Anthropic API to generate a concise list of related terms
    (HyDE-adjacent approach) that are appended to the query before retrieval.

    Parameters
    ----------
    model:
        Anthropic model ID to use for expansion.
    max_terms:
        Maximum number of expansion terms to request.
    api_key:
        Anthropic API key.  Falls back to the ``ANTHROPIC_API_KEY``
        environment variable when not supplied.
    """

    _SYSTEM = (
        "You are a search-query expansion assistant. "
        "Given a user query, return ONLY a JSON array of 5 related single-word "
        "or short-phrase synonyms/related terms that would help retrieve relevant "
        "documents. Example: [\"term1\", \"term2\", \"term3\"]"
    )

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_terms: int = 5,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.max_terms = max_terms
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    # ------------------------------------------------------------------

    def expand(self, query: ProcessedQuery) -> ProcessedQuery:
        if not self._api_key:
            logger.warning("ANTHROPIC_API_KEY not set; skipping LLM expansion.")
            return query

        try:
            import anthropic  # type: ignore

            client = anthropic.Anthropic(api_key=self._api_key)
            message = client.messages.create(
                model=self.model,
                max_tokens=256,
                system=self._SYSTEM,
                messages=[{"role": "user", "content": query.normalised}],
            )
            raw = message.content[0].text.strip()
            import json

            terms: List[str] = json.loads(raw)
            query.expanded_terms = [str(t) for t in terms[: self.max_terms]]
            logger.debug("LLM expansion: added %d terms", len(query.expanded_terms))
        except Exception as exc:  # pragma: no cover
            logger.error("LLM query expansion failed: %s", exc)

        return query
