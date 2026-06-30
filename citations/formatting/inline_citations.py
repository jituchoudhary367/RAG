"""
Inline Citations Formatter
==========================
Inserts citation markers into the generated answer text at the correct
character positions, producing the final cited answer.

Supported output formats
------------------------
  • ``document`` – ``[HR Policy.pdf p.17]``  (default, most readable)
  • ``numeric``  – ``[1]``, ``[2]``, …  (footnote-style)
  • ``author``   – ``[Smith, 2024]``  (academic)
  • ``markdown`` – superscript ``^[1]^``  (Markdown-friendly)
  • ``html``     – ``<sup><a href="#ref-1">[1]</a></sup>``

The formatter respects character offsets produced by the claim extractor
so markers are inserted immediately after the sentence they support.
"""

from __future__ import annotations

import html as _html_lib
import logging
import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from citations.schemas.citation_result import Citation, Reference

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Format enum
# ------------------------------------------------------------------

class MarkerFormat(Enum):
    DOCUMENT = auto()   # [Source p.N]
    NUMERIC  = auto()   # [1]
    AUTHOR   = auto()   # [Author, Year]
    MARKDOWN = auto()   # ^[1]^
    HTML     = auto()   # <sup><a href="#ref-1">[1]</a></sup>


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class InlineCitationConfig:
    format: MarkerFormat = MarkerFormat.DOCUMENT
    insert_after_sentence: bool = True    # insert marker at sentence end
    deduplicate_adjacent: bool = True     # don't repeat same marker twice in a row
    max_source_label_length: int = 40     # truncate long file names


# ------------------------------------------------------------------
# Marker builders
# ------------------------------------------------------------------

def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _build_marker(
    citation: Citation,
    ref_index: int,
    fmt: MarkerFormat,
    max_label: int,
) -> str:
    source = _truncate(citation.source, max_label)
    page   = citation.page

    if fmt == MarkerFormat.NUMERIC:
        return f"[{ref_index}]"

    if fmt == MarkerFormat.DOCUMENT:
        if page:
            return f"[{source} p.{page}]"
        if citation.section:
            sec = _truncate(citation.section, 30)
            return f"[{source} § {sec}]"
        return f"[{source}]"

    if fmt == MarkerFormat.AUTHOR:
        author = citation.evidence.metadata.get("author", source)
        year_match = re.search(r"\b(19|20)\d{2}\b", citation.evidence.metadata.get("created_at", ""))
        year = year_match.group() if year_match else ""
        label = f"{_truncate(author, 20)}, {year}" if year else _truncate(author, 30)
        return f"[{label}]"

    if fmt == MarkerFormat.MARKDOWN:
        return f"^[{ref_index}]^"

    if fmt == MarkerFormat.HTML:
        esc = _html_lib.escape(citation.source)
        tip = f"{esc} p.{page}" if page else esc
        return (
            f'<sup><a href="#ref-{ref_index}" '
            f'title="{tip}">[{ref_index}]</a></sup>'
        )

    return f"[{ref_index}]"


# ------------------------------------------------------------------
# Insertion logic
# ------------------------------------------------------------------

def _find_sentence_end(text: str, char_pos: int) -> int:
    """
    Find the position immediately after the sentence ending at or after
    ``char_pos``.  Returns the position to insert the marker.
    """
    # Try to find the next sentence-ending punctuation
    for i in range(char_pos, min(char_pos + 200, len(text))):
        if text[i] in ".!?" and (i + 1 >= len(text) or text[i + 1] in " \n\t"):
            return i + 1
    return char_pos


def _insert_markers(
    answer: str,
    citations: list[Citation],
    ref_index_map: dict[str, int],
    cfg: InlineCitationConfig,
) -> str:
    """
    Build the cited answer by inserting markers at correct positions.
    Works by accumulating (position, marker) pairs then applying them
    right-to-left so earlier offsets are not invalidated.
    """
    # Build insertion list: (char_position, marker_string)
    insertions: list[tuple[int, str]] = []
    seen_positions: set[int] = set()

    for citation in citations:
        ref_idx = ref_index_map.get(citation.citation_id, 0)
        marker  = _build_marker(citation, ref_idx, cfg.format, cfg.max_source_label_length)

        if cfg.insert_after_sentence:
            pos = _find_sentence_end(answer, citation.claim.end_char)
        else:
            pos = citation.claim.end_char

        # Clamp to string length
        pos = min(pos, len(answer))

        if pos in seen_positions and cfg.deduplicate_adjacent:
            continue
        seen_positions.add(pos)
        insertions.append((pos, marker))

    # Apply right-to-left to keep offsets stable
    insertions.sort(key=lambda x: x[0], reverse=True)
    result = answer
    for pos, marker in insertions:
        result = result[:pos] + " " + marker + result[pos:]

    return result.strip()


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class InlineCitationFormatter:
    """
    Insert citation markers into the generated answer.

    Parameters
    ----------
    config: :class:`InlineCitationConfig`
    """

    def __init__(self, config: Optional[InlineCitationConfig] = None) -> None:
        self.cfg = config or InlineCitationConfig()

    # ------------------------------------------------------------------
    def format(
        self,
        answer: str,
        citations: list[Citation],
        references: list[Reference],
    ) -> str:
        """
        Return the answer with inline citation markers inserted.

        Parameters
        ----------
        answer:     The original generated answer text.
        citations:  Ordered list of :class:`Citation` objects.
        references: Deduplicated :class:`Reference` list (sets the numeric order).
        """
        if not citations:
            return answer

        # Build citation_id → sequential reference index
        ref_index_map: dict[str, int] = {
            ref.citation_id: i + 1
            for i, ref in enumerate(references)
        }
        # Extend to citations that share a reference
        for citation in citations:
            if citation.citation_id not in ref_index_map:
                # Find matching reference by chunk_id
                for ref in references:
                    if ref.chunk_id == citation.chunk_id:
                        ref_index_map[citation.citation_id] = references.index(ref) + 1
                        break

        cited_answer = _insert_markers(answer, citations, ref_index_map, self.cfg)
        logger.info(
            "InlineCitationFormatter: inserted %d markers into answer.", len(citations)
        )
        return cited_answer

    def format_for_llm_context(
        self,
        citations: list[Citation],
        max_chars: int = 8000,
    ) -> str:
        """
        Produce a structured context block for LLM prompt injection:

        ::

            [1] HR Policy.pdf p.17
            Remote work is allowed up to 3 days per week...

            [2] Employee Handbook.pdf p.4
            ...
        """
        parts: list[str] = []
        for i, citation in enumerate(citations, start=1):
            label = _build_marker(
                citation, i, self.cfg.format, self.cfg.max_source_label_length
            )
            snippet = citation.evidence.text[:500].strip()
            parts.append(f"{label}\n{snippet}")

        block = "\n\n".join(parts)
        if len(block) > max_chars:
            block = block[:max_chars] + "\n…[truncated]"
        return block
