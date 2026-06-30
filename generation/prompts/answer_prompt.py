"""
answer_prompt.py
----------------
Assembles the user-turn prompt that injects retrieved context chunks
and the user query into the conversation.

Context is formatted as numbered, labelled blocks so the model can
produce accurate doc_id / chunk_id citations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Context formatter
# ---------------------------------------------------------------------------


def _format_context_block(idx: int, chunk: Dict[str, Any]) -> str:
    """Render a single chunk as a labelled context block."""
    source_tag = f" | source: {chunk['source']}" if chunk.get("source") else ""
    return (
        f"[{idx}] doc_id={chunk['doc_id']} chunk_id={chunk['chunk_id']}"
        f"{source_tag}\n"
        f"{chunk['text'].strip()}"
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


class AnswerPromptBuilder:
    """
    Builds the user-turn message sent to the LLM.

    Parameters
    ----------
    max_context_chars:
        Hard character limit for the aggregated context body.  Chunks are
        included in order until this limit is reached, ensuring the prompt
        never overflows the model context window.
    """

    def __init__(self, max_context_chars: int = 12_000) -> None:
        self.max_context_chars = max_context_chars

    # ------------------------------------------------------------------

    def build(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        extra_instructions: Optional[str] = None,
    ) -> str:
        """
        Compose the full user-turn prompt.

        Parameters
        ----------
        query:
            The user's question.
        chunks:
            Retrieved context chunks, each a dict with keys
            ``doc_id``, ``chunk_id``, ``text``, and optionally ``source``.
        extra_instructions:
            Optional additional instructions appended before the question.

        Returns
        -------
        str
            Formatted user-turn prompt ready to send to the LLM.
        """
        if not chunks:
            raise ValueError("At least one context chunk is required.")
        if not query.strip():
            raise ValueError("Query must not be empty.")

        context_body = self._build_context(chunks)
        sections = [
            "## Context",
            context_body,
        ]
        if extra_instructions:
            sections += ["## Additional instructions", extra_instructions.strip()]

        sections += ["## Question", query.strip()]
        return "\n\n".join(sections)

    # ------------------------------------------------------------------

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        blocks: List[str] = []
        total = 0
        for idx, chunk in enumerate(chunks, start=1):
            block = _format_context_block(idx, chunk)
            if total + len(block) > self.max_context_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)
