"""
query_processor.py
------------------
Normalises, tokenises, and validates raw user queries before they
are dispatched to the sparse and dense retrieval stages.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import List

from retrieval.schemas.retrieval_result import ProcessedQuery

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "shall",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s-]", re.UNICODE)


# ---------------------------------------------------------------------------
# Public processor
# ---------------------------------------------------------------------------


class QueryProcessor:
    """
    Transforms a raw query string into a :class:`ProcessedQuery`.

    Steps
    -----
    1. Unicode normalisation (NFKC)
    2. Lower-case
    3. Strip punctuation (preserve hyphens for compound terms)
    4. Collapse whitespace
    5. Tokenise on whitespace
    6. Optionally remove stopwords
    """

    def __init__(self, remove_stopwords: bool = False, min_token_length: int = 2) -> None:
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, raw_query: str) -> ProcessedQuery:
        """
        Process *raw_query* and return a :class:`ProcessedQuery`.

        Parameters
        ----------
        raw_query:
            The user-supplied query string.

        Returns
        -------
        ProcessedQuery
            Normalised text, token list, and empty embedding placeholder.

        Raises
        ------
        ValueError
            If the query is empty after normalisation.
        """
        if not raw_query or not raw_query.strip():
            raise ValueError("Query must not be empty.")

        normalised = self._normalise(raw_query)
        tokens = self._tokenise(normalised)

        if not tokens:
            raise ValueError(
                f"Query '{raw_query}' produced no usable tokens after normalisation."
            )

        logger.debug("Processed query '%s' → tokens=%s", raw_query, tokens)

        return ProcessedQuery(
            original=raw_query,
            normalised=normalised,
            tokens=tokens,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _normalise(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.lower()
        text = _NON_ALNUM_RE.sub(" ", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        return text

    def _tokenise(self, text: str) -> List[str]:
        tokens = text.split()
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in _STOPWORDS]
        tokens = [t for t in tokens if len(t) >= self.min_token_length]
        return tokens
