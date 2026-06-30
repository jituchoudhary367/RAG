"""
citation_builder.py
-------------------
Enriches raw LLM citation pointers (``doc_id`` + ``chunk_id``) with
full metadata drawn from the retrieved context chunks.

The LLM only emits ``doc_id`` / ``chunk_id`` pairs; this module hydrates
them into typed :class:`Citation` objects with source paths, relevance
scores, and short text snippets.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from generation.schemas.answer_response import Citation, RawLLMOutput

logger = logging.getLogger(__name__)

_SNIPPET_MAX_CHARS = 280


class CitationBuilder:
    """
    Hydrate raw citation pointers with full chunk metadata.

    Parameters
    ----------
    snippet_chars:
        Maximum characters to include in the ``snippet`` field.
    """

    def __init__(self, snippet_chars: int = _SNIPPET_MAX_CHARS) -> None:
        self.snippet_chars = snippet_chars

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        raw_output: RawLLMOutput,
        context_chunks: List[Dict[str, Any]],
    ) -> List[Citation]:
        """
        Produce enriched :class:`Citation` objects.

        Parameters
        ----------
        raw_output:
            Parsed LLM output containing raw citation pointers.
        context_chunks:
            Retrieved context chunks passed to the LLM.  Each must have
            ``chunk_id``, ``doc_id``, ``text``, and optionally ``source``
            and ``final_score``.

        Returns
        -------
        List[Citation]
            Deduplicated, enriched citations ordered as the model emitted them.
        """
        chunk_index: Dict[str, Dict[str, Any]] = {
            c["chunk_id"]: c for c in context_chunks
        }

        seen: set[str] = set()
        citations: List[Citation] = []

        for raw_cite in raw_output.citations:
            cid = raw_cite.get("chunk_id", "")
            did = raw_cite.get("doc_id", "")

            if cid in seen:
                continue
            seen.add(cid)

            chunk = chunk_index.get(cid)
            if chunk is None:
                logger.warning(
                    "Citation references unknown chunk_id '%s'; skipping.", cid
                )
                continue

            citations.append(
                Citation(
                    doc_id=did or chunk.get("doc_id", ""),
                    chunk_id=cid,
                    source=chunk.get("source"),
                    relevance_score=chunk.get("final_score"),
                    snippet=self._extract_snippet(chunk.get("text", "")),
                )
            )

        logger.debug("CitationBuilder: %d raw → %d enriched.", len(raw_output.citations), len(citations))
        return citations

    # ------------------------------------------------------------------

    def _extract_snippet(self, text: str) -> Optional[str]:
        """Return a leading snippet of *text* trimmed to a sentence boundary."""
        if not text:
            return None
        text = text.strip()
        if len(text) <= self.snippet_chars:
            return text

        truncated = text[: self.snippet_chars]
        # Try to end on a sentence boundary
        for sep in (".", "!", "?"):
            idx = truncated.rfind(sep)
            if idx > self.snippet_chars // 2:
                return truncated[: idx + 1].strip()

        return truncated.rstrip() + "…"
