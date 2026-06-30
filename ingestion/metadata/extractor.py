"""
Metadata Extractor for RAG Ingestion Pipeline
==============================================
Merges and enriches metadata from any UnifiedDocument produced by the loaders.

Produces a canonical MetadataRecord with:
  • Provenance fields (source path, type, ingest timestamp, pipeline version)
  • Content statistics (word count, char count, sentence count, token estimate)
  • Structural fields (page count, section count, table count, heading list)
  • Source-specific fields forwarded from the loader (PDF author, email sender…)
  • Custom tags / labels injected by the caller
  • Computed quality signals (text density, avg sentence length)
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Pipeline version stamp – bump when the extraction logic changes so
# re-ingestion can be triggered selectively.
# ------------------------------------------------------------------
PIPELINE_VERSION = "1.0.0"

# Rough BPE token estimate: ~4 chars per token (GPT-style)
CHARS_PER_TOKEN = 4.0

# ------------------------------------------------------------------
# Sentence splitter (no NLTK required)
# ------------------------------------------------------------------
_RE_SENTENCE_END = re.compile(
    r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s"
)


def _sentence_count(text: str) -> int:
    """Fast sentence count without NLTK."""
    sentences = _RE_SENTENCE_END.split(text.strip())
    return max(1, len([s for s in sentences if s.strip()]))


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _char_count(text: str) -> int:
    return len(text)


def _token_estimate(char_count: int) -> int:
    return max(1, round(char_count / CHARS_PER_TOKEN))


# ------------------------------------------------------------------
# Canonical metadata record
# ------------------------------------------------------------------

@dataclass
class ContentStats:
    char_count: int = 0
    word_count: int = 0
    sentence_count: int = 0
    token_estimate: int = 0
    avg_sentence_length_words: float = 0.0
    text_density: float = 0.0          # chars per page / section


@dataclass
class StructureInfo:
    page_count: int = 0
    section_count: int = 0
    table_count: int = 0
    heading_count: int = 0
    headings: list[str] = field(default_factory=list)
    has_tables: bool = False
    has_images: bool = False


@dataclass
class ProvenanceInfo:
    doc_id: str = ""
    source_path: str = ""
    source_type: str = ""              # "pdf" | "docx" | "html" | "markdown" | "email" …
    file_name: str = ""
    file_size_bytes: int = 0
    content_hash: str = ""
    ingest_timestamp: float = field(default_factory=time.time)
    pipeline_version: str = PIPELINE_VERSION


@dataclass
class MetadataRecord:
    provenance: ProvenanceInfo
    content_stats: ContentStats
    structure: StructureInfo
    title: str = ""
    language: str = ""                 # ISO 639-1 if detected
    tags: list[str] = field(default_factory=list)
    custom: dict[str, Any] = field(default_factory=dict)
    # Source-specific pass-through (author, email sender, confluence space…)
    source_metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def doc_id(self) -> str:
        return self.provenance.doc_id

    @property
    def source_type(self) -> str:
        return self.provenance.source_type


# ------------------------------------------------------------------
# Language detection (optional)
# ------------------------------------------------------------------

def _detect_language(text: str) -> str:
    try:
        from langdetect import detect
        from langdetect.lang_detect_exception import LangDetectException
        return detect(text[:3000])
    except Exception:
        return ""


# ------------------------------------------------------------------
# Per-source structure parsers
# ------------------------------------------------------------------

def _extract_pdf_structure(doc: Any) -> StructureInfo:
    pages = getattr(doc, "pages", [])
    table_count = sum(len(getattr(p, "tables", [])) for p in pages)
    image_count = sum(getattr(p, "images_count", 0) for p in pages)
    return StructureInfo(
        page_count=getattr(doc, "page_count", len(pages)),
        table_count=table_count,
        has_tables=table_count > 0,
        has_images=image_count > 0,
    )


def _extract_docx_structure(doc: Any) -> StructureInfo:
    sections = getattr(doc, "sections", [])
    tables = [t for s in sections for t in getattr(s, "tables", [])]
    headings = [s.heading for s in sections if getattr(s, "heading", "")]
    return StructureInfo(
        section_count=len(sections),
        table_count=len(tables),
        has_tables=bool(tables),
        heading_count=len(headings),
        headings=headings[:50],   # cap to avoid oversized records
    )


def _extract_html_structure(doc: Any) -> StructureInfo:
    headings = getattr(doc, "headings", [])
    return StructureInfo(
        heading_count=len(headings),
        headings=headings[:50],
    )


_STRUCTURE_EXTRACTORS = {
    "pdf": _extract_pdf_structure,
    "docx": _extract_docx_structure,
    "html": _extract_html_structure,
    "markdown": _extract_html_structure,   # same shape
    "email": lambda _: StructureInfo(),
    "confluence": _extract_html_structure,
    "sharepoint": _extract_html_structure,
}


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class MetadataExtractor:
    """
    Extract and enrich metadata from any :class:`UnifiedDocument`.

    Parameters
    ----------
    detect_language:
        Whether to run language detection (requires langdetect).
    custom_tags:
        Static tags applied to every document (e.g. ["batch-2025-Q1"]).
    id_prefix:
        Optional prefix prepended to generated doc IDs.
    """

    def __init__(
        self,
        detect_language: bool = False,
        custom_tags: Optional[list[str]] = None,
        id_prefix: str = "",
    ) -> None:
        self.detect_language = detect_language
        self.custom_tags = list(custom_tags or [])
        self.id_prefix = id_prefix

    # ------------------------------------------------------------------
    def extract(
        self,
        doc: Any,
        extra_tags: Optional[list[str]] = None,
        extra_custom: Optional[dict] = None,
    ) -> MetadataRecord:
        """
        Build a :class:`MetadataRecord` from a UnifiedDocument.

        Parameters
        ----------
        doc:          Any UnifiedDocument produced by the loaders.
        extra_tags:   Per-document tags merged with constructor-level tags.
        extra_custom: Per-document custom fields.
        """
        content: str = getattr(doc, "content", "") or ""
        source_type: str = getattr(doc, "source_type", "unknown")
        source_path: str = getattr(doc, "source_path", "")
        raw_meta: dict = getattr(doc, "metadata", {}) or {}

        # ---- Provenance ----
        doc_id = self._generate_id(source_path, content)
        file_path = Path(source_path) if source_path else Path(".")
        provenance = ProvenanceInfo(
            doc_id=doc_id,
            source_path=source_path,
            source_type=source_type,
            file_name=raw_meta.get("file_name") or file_path.name,
            file_size_bytes=int(raw_meta.get("file_size_bytes") or 0),
            content_hash=getattr(doc, "content_hash", "") or _sha256(content),
        )

        # ---- Content stats ----
        char_ct = _char_count(content)
        word_ct = _word_count(content)
        sent_ct = _sentence_count(content)
        content_stats = ContentStats(
            char_count=char_ct,
            word_count=word_ct,
            sentence_count=sent_ct,
            token_estimate=_token_estimate(char_ct),
            avg_sentence_length_words=round(word_ct / sent_ct, 2) if sent_ct else 0.0,
            text_density=self._compute_text_density(doc, char_ct),
        )

        # ---- Structure ----
        extractor_fn = _STRUCTURE_EXTRACTORS.get(source_type)
        if extractor_fn:
            structure = extractor_fn(doc)
        else:
            structure = StructureInfo()

        # ---- Language ----
        language = ""
        if self.detect_language and content:
            language = _detect_language(content)

        # ---- Tags / custom ----
        all_tags = list(self.custom_tags)
        if extra_tags:
            all_tags.extend(extra_tags)
        all_tags = list(dict.fromkeys(all_tags))   # deduplicate, preserve order

        custom: dict = dict(extra_custom or {})

        # ---- Source metadata pass-through ----
        # Keep only string-serialisable values; drop internal pipeline keys
        _skip = {"file_name", "file_size_bytes", "extraction_method"}
        source_metadata = {
            k: v for k, v in raw_meta.items()
            if k not in _skip and _is_serialisable(v)
        }

        return MetadataRecord(
            provenance=provenance,
            content_stats=content_stats,
            structure=structure,
            title=str(getattr(doc, "title", "") or ""),
            language=language,
            tags=all_tags,
            custom=custom,
            source_metadata=source_metadata,
        )

    # ------------------------------------------------------------------
    def extract_batch(
        self,
        docs: list[Any],
        extra_tags: Optional[list[str]] = None,
    ) -> list[MetadataRecord]:
        return [self.extract(doc, extra_tags=extra_tags) for doc in docs]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _generate_id(self, source_path: str, content: str) -> str:
        base = _sha256(f"{source_path}:{content[:256]}")[:16]
        return f"{self.id_prefix}{base}" if self.id_prefix else base

    @staticmethod
    def _compute_text_density(doc: Any, char_count: int) -> float:
        """Characters per structural unit (page or section)."""
        pages = getattr(doc, "page_count", 0) or 0
        sections = len(getattr(doc, "sections", [])) or 0
        units = pages or sections or 1
        return round(char_count / units, 2)


# ------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _is_serialisable(value: Any) -> bool:
    try:
        import json
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------
# Module-level convenience
# ------------------------------------------------------------------

def extract_metadata(
    doc: Any,
    detect_language: bool = False,
    tags: Optional[list[str]] = None,
) -> MetadataRecord:
    """One-shot extraction with sensible defaults."""
    return MetadataExtractor(detect_language=detect_language).extract(
        doc, extra_tags=tags
    )
