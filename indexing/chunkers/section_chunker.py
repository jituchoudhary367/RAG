"""
Section Chunker
===============
Splits documents by structural boundaries (headings, page breaks, explicit
section markers) rather than by semantic distance.

Best suited for:
  • Policy / legal documents with clear numbered sections
  • Technical documentation with heading hierarchies
  • DOCX files where the loader already extracted section objects
  • Confluence / SharePoint pages with H1-H6 structure

Strategy:
  1. If the source document exposes structured sections (DOCX, HTML), iterate them.
  2. Otherwise, detect heading patterns in the raw text via regex.
  3. Apply max-token splitting within each section if it exceeds the cap.
  4. Yield :class:`~indexing.schemas.chunk.Chunk` objects with accurate section labels.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TIKTOKEN_AVAILABLE = False

from indexing.schemas.chunk import Chunk, ChunkMetadata

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class SectionChunkerConfig:
    max_tokens: int = 512
    min_tokens: int = 32
    tokeniser: str = "cl100k_base"
    overlap_sentences: int = 1       # sentences of context carried forward
    heading_pattern: str = (
        r"^(?:#{1,6}\s+.+|"            # Markdown headings
        r"\d+(\.\d+)*\s+[A-Z].+|"      # Numbered: "1.2 Overview"
        r"[A-Z][A-Z\s]{4,}|"           # ALL-CAPS headings
        r"(?:SECTION|CHAPTER|PART)\s+\w+)"  # Explicit labels
    )
    include_heading_in_chunk: bool = True


# ------------------------------------------------------------------
# Token counting
# ------------------------------------------------------------------

def _count_tokens(text: str, encoding_name: str) -> int:
    if _TIKTOKEN_AVAILABLE:
        try:
            enc = tiktoken.get_encoding(encoding_name)
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


# ------------------------------------------------------------------
# Sentence splitter (lightweight, no heavy deps)
# ------------------------------------------------------------------

_RE_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")


def _split_sentences(text: str) -> list[str]:
    parts = _RE_SENT_END.split(text)
    return [p.strip() for p in parts if p.strip()]


# ------------------------------------------------------------------
# Section detection from raw text
# ------------------------------------------------------------------

def _detect_sections_from_text(
    text: str, heading_re: re.Pattern
) -> list[tuple[str, str]]:
    """
    Return list of (heading, body) tuples parsed from raw text.
    The first section may have an empty heading (document preamble).
    """
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_body: list[str] = []

    for line in lines:
        if heading_re.match(line.strip()):
            if current_body or current_heading:
                sections.append((current_heading, "\n".join(current_body).strip()))
            current_heading = line.strip()
            current_body = []
        else:
            current_body.append(line)

    if current_body or current_heading:
        sections.append((current_heading, "\n".join(current_body).strip()))

    return sections


def _detect_sections_from_doc(doc: Any) -> Optional[list[tuple[str, str]]]:
    """
    Try to read pre-parsed sections from a DOCX or HTML UnifiedDocument.
    Returns None if the document does not expose structured sections.
    """
    sections = getattr(doc, "sections", None)
    if not sections:
        # HTML UnifiedDocument exposes headings but not body split – fall back
        return None

    result: list[tuple[str, str]] = []
    for sec in sections:
        heading = getattr(sec, "heading", "") or ""
        text = getattr(sec, "text", "") or ""

        # Append table content as pipe-separated rows
        tables = getattr(sec, "tables", []) or []
        table_texts = []
        for tbl in tables:
            for row in tbl:
                table_texts.append(" | ".join(str(c) for c in row))
        if table_texts:
            text = text + "\n" + "\n".join(table_texts)

        result.append((heading, text.strip()))

    return result if result else None


# ------------------------------------------------------------------
# Token-aware sub-splitting
# ------------------------------------------------------------------

def _split_by_tokens(
    text: str,
    heading: str,
    max_tokens: int,
    overlap_sentences: int,
    tokeniser: str,
    include_heading: bool,
) -> list[str]:
    """
    Split a single section's body into token-capped sub-chunks.
    Carries ``overlap_sentences`` from the previous sub-chunk forward
    to preserve context across boundaries.
    """
    prefix = (heading + "\n") if (heading and include_heading) else ""
    sentences = _split_sentences(text)
    if not sentences:
        return [prefix + text] if text.strip() else []

    sub_chunks: list[str] = []
    current: list[str] = []
    current_tokens = _count_tokens(prefix, tokeniser)

    for sent in sentences:
        sent_tokens = _count_tokens(sent, tokeniser)
        if current_tokens + sent_tokens > max_tokens and current:
            sub_chunks.append(prefix + " ".join(current))
            # Carry overlap
            overlap = current[-overlap_sentences:] if overlap_sentences else []
            current = overlap
            current_tokens = _count_tokens(prefix + " ".join(overlap), tokeniser)
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        sub_chunks.append(prefix + " ".join(current))

    return sub_chunks


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class SectionChunker:
    """
    Split a document into :class:`Chunk` objects aligned to its structural
    sections (headings, numbered items, page boundaries).

    Usage
    -----
    ::

        chunker = SectionChunker(cfg)
        chunks = chunker.chunk(unified_doc)
    """

    def __init__(self, config: Optional[SectionChunkerConfig] = None) -> None:
        self.cfg = config or SectionChunkerConfig()
        self._heading_re = re.compile(
            self.cfg.heading_pattern, re.MULTILINE
        )

    # ------------------------------------------------------------------
    def chunk(self, doc: Any) -> list[Chunk]:
        """Chunk a UnifiedDocument from the ingestion layer."""
        text: str = getattr(doc, "content", "") or ""
        if not text.strip():
            logger.warning("Empty content – skipping.")
            return []

        doc_id = self._get_doc_id(doc)
        parent_doc = (getattr(doc, "metadata", {}) or {}).get("file_name", "") \
                     or getattr(doc, "source_path", "")
        raw_meta: dict = getattr(doc, "metadata", {}) or {}
        chunk_meta = ChunkMetadata.from_document_metadata(raw_meta)

        # Prefer structured sections if available
        structured = _detect_sections_from_doc(doc)
        if structured:
            section_pairs = structured
            logger.debug("Using structured sections (%d) for doc '%s'.", len(section_pairs), doc_id)
        else:
            section_pairs = _detect_sections_from_text(text, self._heading_re)
            logger.debug("Detected %d text sections for doc '%s'.", len(section_pairs), doc_id)

        chunks: list[Chunk] = []
        chunk_index = 0
        cursor = 0

        for heading, body in section_pairs:
            if not body.strip() and not heading.strip():
                continue

            content = body if body.strip() else heading
            token_count = _count_tokens(content, self.cfg.tokeniser)

            if token_count <= self.cfg.max_tokens:
                sub_texts = [
                    (f"{heading}\n{body}" if (heading and self.cfg.include_heading_in_chunk) else body)
                    .strip()
                ]
            else:
                sub_texts = _split_by_tokens(
                    body, heading, self.cfg.max_tokens,
                    self.cfg.overlap_sentences, self.cfg.tokeniser,
                    self.cfg.include_heading_in_chunk,
                )

            for sub in sub_texts:
                if not sub.strip():
                    continue
                if _count_tokens(sub, self.cfg.tokeniser) < self.cfg.min_tokens:
                    logger.debug("Skipping under-min chunk in section '%s'.", heading)
                    continue

                start = text.find(sub[:40], cursor)
                if start == -1:
                    start = cursor
                end = start + len(sub)

                chunks.append(Chunk(
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    chunk_text=sub,
                    token_count=_count_tokens(sub, self.cfg.tokeniser),
                    parent_doc=parent_doc,
                    section=heading,
                    metadata=chunk_meta,
                    start_char=start,
                    end_char=end,
                    chunk_type="section",
                ))
                chunk_index += 1
                cursor = end

        logger.info(
            "SectionChunker produced %d chunks for doc '%s'.", len(chunks), doc_id
        )
        return chunks

    # ------------------------------------------------------------------
    @staticmethod
    def _get_doc_id(doc: Any) -> str:
        for attr in ("doc_id", "content_hash", "source_path"):
            v = getattr(doc, attr, None)
            if v:
                return str(v)
        return "unknown"
