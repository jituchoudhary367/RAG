"""
Page Mapper
===========
Resolves the exact page number for a chunk of text within its source PDF.

When the vector store already stores ``page_number`` in the chunk payload,
this mapper is a pass-through.  When page numbers are missing (common for
HTML, DOCX, or chunks that span multiple pages), the mapper performs a
substring search within the PDF using PyMuPDF, falling back to pdfplumber.

Features
--------
  • PyMuPDF primary   – fast full-text search via ``Page.search_for``
  • pdfplumber fallback – pattern matching on extracted page text
  • Page number cache  – avoids re-opening the same PDF for every chunk
  • Path resolver      – supports absolute paths, relative paths, and a
    configurable base directory
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import fitz   # PyMuPDF
    _FITZ_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FITZ_AVAILABLE = False

try:
    import pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PDFPLUMBER_AVAILABLE = False

from citations.schemas.citation_result import Citation, Evidence

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

# Number of characters from the chunk text used as the search probe
_PROBE_LENGTH = 80
# Minimum probe length (shorter texts fall back to full text)
_MIN_PROBE = 20


# ------------------------------------------------------------------
# PDF page search
# ------------------------------------------------------------------

def _clean_probe(text: str, length: int) -> str:
    """Extract a clean search probe from the start of a chunk."""
    probe = text.strip()[:length]
    # Remove newlines and multiple spaces for cross-page robustness
    probe = re.sub(r"\s+", " ", probe).strip()
    return probe


@lru_cache(maxsize=32)
def _load_fitz_doc(pdf_path: str):
    """Cache open fitz documents (LRU, max 32 files)."""
    return fitz.open(pdf_path)


def _search_fitz(pdf_path: str, probe: str) -> Optional[int]:
    """
    Return 1-based page number where ``probe`` first appears.
    Uses PyMuPDF's fast text search.
    """
    try:
        doc = _load_fitz_doc(pdf_path)
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            hits = page.search_for(probe, quads=False)
            if hits:
                return page_idx + 1   # 1-based
    except Exception as exc:
        logger.debug("fitz search error in '%s': %s", pdf_path, exc)
    return None


def _search_pdfplumber(pdf_path: str, probe: str) -> Optional[int]:
    """
    Fallback: open PDF with pdfplumber and scan each page's extracted text.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if probe.lower() in text.lower():
                    return page_idx + 1
    except Exception as exc:
        logger.debug("pdfplumber search error in '%s': %s", pdf_path, exc)
    return None


def _find_page_in_pdf(pdf_path: str, chunk_text: str) -> Optional[int]:
    """Try both engines to find the page number."""
    probe_len = max(len(chunk_text.split()[0]) * 5, _MIN_PROBE)
    probe = _clean_probe(chunk_text, min(probe_len, _PROBE_LENGTH))
    if not probe:
        return None

    if _FITZ_AVAILABLE:
        page = _search_fitz(pdf_path, probe)
        if page:
            return page

    if _PDFPLUMBER_AVAILABLE:
        return _search_pdfplumber(pdf_path, probe)

    return None


# ------------------------------------------------------------------
# Path resolution
# ------------------------------------------------------------------

def _resolve_pdf_path(
    source: str,
    base_dir: Optional[Path],
) -> Optional[Path]:
    """
    Resolve a PDF source string to an absolute Path.
    Tries: as-is → relative to base_dir → just the filename in base_dir.
    """
    candidates = [Path(source)]
    if base_dir:
        candidates.append(base_dir / source)
        candidates.append(base_dir / Path(source).name)

    for p in candidates:
        if p.exists() and p.suffix.lower() == ".pdf":
            return p.resolve()
    return None


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class PageMapper:
    """
    Resolve page numbers for citations whose evidence comes from PDF sources.

    Non-PDF sources (HTML, DOCX, Markdown, email) are returned unchanged.

    Parameters
    ----------
    pdf_base_dir:
        Root directory where PDF files are stored.  Used to resolve
        relative source paths.
    cache_results:
        If True, resolved page numbers are cached in memory so the same
        chunk is never searched twice.
    """

    def __init__(
        self,
        pdf_base_dir: Optional[str | Path] = None,
        cache_results: bool = True,
    ) -> None:
        self.pdf_base_dir = Path(pdf_base_dir) if pdf_base_dir else None
        self.cache_results = cache_results
        self._cache: dict[str, Optional[int]] = {}   # chunk_id → page

    # ------------------------------------------------------------------
    def resolve(self, citation: Citation) -> Citation:
        """
        Attempt to fill in ``evidence.page_number`` if it is currently None.
        Returns the same Citation object (mutated in place).
        """
        evidence = citation.evidence

        # Already have a page number – nothing to do
        if evidence.page_number is not None:
            return citation

        # Only attempt PDF resolution
        source = evidence.source or ""
        if not source.lower().endswith(".pdf"):
            return citation

        page = self._lookup(evidence)
        if page is not None:
            evidence.page_number = page
            logger.debug(
                "PageMapper: resolved chunk '%s' → page %d in '%s'.",
                evidence.chunk_id, page, source,
            )
        else:
            logger.debug(
                "PageMapper: could not resolve page for chunk '%s' in '%s'.",
                evidence.chunk_id, source,
            )
        return citation

    def resolve_all(self, citations: list[Citation]) -> list[Citation]:
        """Resolve page numbers for a list of citations."""
        return [self.resolve(c) for c in citations]

    # ------------------------------------------------------------------
    def resolve_evidence(self, evidence: Evidence) -> Evidence:
        """Resolve page for a bare Evidence object (outside a Citation)."""
        if evidence.page_number is not None:
            return evidence
        if not (evidence.source or "").lower().endswith(".pdf"):
            return evidence
        page = self._lookup(evidence)
        if page is not None:
            evidence.page_number = page
        return evidence

    # ------------------------------------------------------------------
    def _lookup(self, evidence: Evidence) -> Optional[int]:
        key = evidence.chunk_id

        if self.cache_results and key in self._cache:
            return self._cache[key]

        pdf_path = _resolve_pdf_path(evidence.source, self.pdf_base_dir)
        page: Optional[int] = None

        if pdf_path:
            page = _find_page_in_pdf(str(pdf_path), evidence.text)
        else:
            logger.debug(
                "PageMapper: PDF not found for source '%s'.", evidence.source
            )

        if self.cache_results:
            self._cache[key] = page
        return page

    # ------------------------------------------------------------------
    def clear_cache(self) -> None:
        self._cache.clear()
        # Also clear the LRU cache on the fitz loader
        if _FITZ_AVAILABLE:
            _load_fitz_doc.cache_clear()
