"""
PDF Loader for RAG Ingestion Pipeline
======================================
Supports: native text PDFs, scanned/image PDFs (via OCR fallback),
          multi-column layouts, embedded tables, password-protected files.

Strategy:
  1. Attempt fast text extraction via PyMuPDF (fitz).
  2. If yield is below MIN_TEXT_DENSITY (likely scanned), fall back to
     pdfplumber for structure-aware extraction.
  3. If pdfplumber also yields sparse text, raise a flag for OCR routing.
  4. Normalize and return a UnifiedDocument.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Lazy imports – only fail at call-time so the module remains importable
# even when optional deps are absent.
# ------------------------------------------------------------------
try:
    import fitz  # PyMuPDF
    _FITZ_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FITZ_AVAILABLE = False
    logger.warning("PyMuPDF (fitz) not installed – PDF text extraction degraded.")

try:
    import pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber not installed – table extraction unavailable.")

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
MIN_TEXT_DENSITY: float = 0.05   # chars-per-page below which we suspect scan
MAX_PAGE_CHARS: int = 50_000     # safety cap per page to prevent memory blow-up
SUPPORTED_EXTENSIONS = {".pdf"}


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------
@dataclass
class PageContent:
    page_number: int          # 1-based
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)
    images_count: int = 0
    width: float = 0.0
    height: float = 0.0


@dataclass
class UnifiedDocument:
    """Canonical representation consumed by the rest of the pipeline."""
    source_path: str
    source_type: str                          # "pdf"
    title: str
    content: str                              # full concatenated text
    pages: list[PageContent]
    metadata: dict
    content_hash: str
    page_count: int
    is_scanned: bool = False
    needs_ocr: bool = False
    extraction_method: str = "pymupdf"        # "pymupdf" | "pdfplumber" | "hybrid"


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _text_density(pages_text: list[str], page_count: int) -> float:
    if page_count == 0:
        return 0.0
    total_chars = sum(len(t.strip()) for t in pages_text)
    return total_chars / page_count


def _clean_page_text(raw: str) -> str:
    """Remove control characters and excessive whitespace from a page."""
    # Drop null bytes and other ASCII control chars except tab/newline
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw)
    # Collapse runs of 3+ blank lines to two
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    # Strip trailing whitespace per line
    lines = [line.rstrip() for line in raw.splitlines()]
    return "\n".join(lines).strip()


# ------------------------------------------------------------------
# PyMuPDF extraction
# ------------------------------------------------------------------

def _extract_with_pymupdf(doc_path: Path, password: Optional[str]) -> tuple[list[PageContent], dict]:
    """Return (pages, pdf_metadata). Raises RuntimeError on unrecoverable error."""
    if not _FITZ_AVAILABLE:
        raise RuntimeError("PyMuPDF is not installed.")

    pages: list[PageContent] = []
    pdf_meta: dict = {}

    with fitz.open(str(doc_path)) as pdf:
        if pdf.is_encrypted:
            if password is None:
                raise PermissionError(f"PDF is encrypted and no password was provided: {doc_path}")
            if not pdf.authenticate(password):
                raise PermissionError(f"Incorrect password for PDF: {doc_path}")

        raw_meta = pdf.metadata or {}
        pdf_meta = {k: v for k, v in raw_meta.items() if v}  # drop empty fields

        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            raw_text = page.get_text("text") or ""
            # Safety cap
            if len(raw_text) > MAX_PAGE_CHARS:
                logger.warning(
                    "Page %d of %s exceeds MAX_PAGE_CHARS (%d) – truncating.",
                    page_idx + 1, doc_path.name, MAX_PAGE_CHARS,
                )
                raw_text = raw_text[:MAX_PAGE_CHARS]

            image_list = page.get_images(full=False)
            rect = page.rect

            pages.append(PageContent(
                page_number=page_idx + 1,
                text=_clean_page_text(raw_text),
                images_count=len(image_list),
                width=rect.width,
                height=rect.height,
            ))

    return pages, pdf_meta


# ------------------------------------------------------------------
# pdfplumber extraction (fallback / table-enrichment)
# ------------------------------------------------------------------

def _extract_with_pdfplumber(doc_path: Path, password: Optional[str]) -> tuple[list[PageContent], dict]:
    """Return (pages, pdf_metadata). Better for tables and multi-column."""
    if not _PDFPLUMBER_AVAILABLE:
        raise RuntimeError("pdfplumber is not installed.")

    pages: list[PageContent] = []
    pdf_meta: dict = {}

    open_kwargs: dict = {}
    if password:
        open_kwargs["password"] = password

    with pdfplumber.open(str(doc_path), **open_kwargs) as pdf:
        pdf_meta = pdf.metadata or {}

        for page_idx, page in enumerate(pdf.pages):
            raw_text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            if len(raw_text) > MAX_PAGE_CHARS:
                raw_text = raw_text[:MAX_PAGE_CHARS]

            # Extract tables as list[list[str | None]]
            raw_tables = page.extract_tables() or []
            tables: list[list[list[str]]] = []
            for tbl in raw_tables:
                cleaned = [
                    [str(cell).strip() if cell is not None else "" for cell in row]
                    for row in tbl
                ]
                tables.append(cleaned)

            pages.append(PageContent(
                page_number=page_idx + 1,
                text=_clean_page_text(raw_text),
                tables=tables,
                width=float(page.width or 0),
                height=float(page.height or 0),
            ))

    return pages, pdf_meta


# ------------------------------------------------------------------
# Hybrid strategy
# ------------------------------------------------------------------

def _merge_pages(primary: list[PageContent], secondary: list[PageContent]) -> list[PageContent]:
    """
    Merge pdfplumber table data into PyMuPDF page objects.
    Assumes both lists are aligned (same page count).
    """
    if len(primary) != len(secondary):
        logger.warning("Page count mismatch during merge – using primary only.")
        return primary

    merged = []
    for p, s in zip(primary, secondary):
        # Keep PyMuPDF text (generally better for prose), add tables from pdfplumber
        merged.append(PageContent(
            page_number=p.page_number,
            text=p.text or s.text,
            tables=s.tables,
            images_count=p.images_count,
            width=p.width,
            height=p.height,
        ))
    return merged


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class PDFLoader:
    """
    Load a PDF file and return a :class:`UnifiedDocument`.

    Parameters
    ----------
    min_text_density:
        Characters-per-page below which the PDF is considered scanned.
    password:
        Optional decryption password.
    use_hybrid:
        When True, always merges PyMuPDF text with pdfplumber tables.
    """

    def __init__(
        self,
        min_text_density: float = MIN_TEXT_DENSITY,
        password: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> None:
        self.min_text_density = min_text_density
        self.password = password
        self.use_hybrid = use_hybrid

    # ------------------------------------------------------------------
    def load(self, path: str | Path) -> UnifiedDocument:
        """
        Parse a PDF and return a UnifiedDocument.

        Raises
        ------
        FileNotFoundError
            If the path does not exist.
        ValueError
            If the file is not a PDF.
        PermissionError
            If the PDF is encrypted and the password is wrong / missing.
        RuntimeError
            If all extraction strategies fail.
        """
        doc_path = Path(path).resolve()
        self._validate(doc_path)

        logger.info("Loading PDF: %s", doc_path)

        pages, pdf_meta, method = self._extract(doc_path)

        page_count = len(pages)
        pages_text = [p.text for p in pages]
        density = _text_density(pages_text, page_count)
        is_scanned = density < self.min_text_density
        needs_ocr = is_scanned and all(p.images_count > 0 for p in pages)

        if is_scanned:
            logger.warning(
                "Low text density (%.2f chars/page) in %s – likely scanned. "
                "needs_ocr=%s",
                density, doc_path.name, needs_ocr,
            )

        full_text = self._build_full_text(pages)
        content_hash = _compute_hash(full_text)
        title = (
            pdf_meta.get("title")
            or pdf_meta.get("Title")
            or doc_path.stem
        )

        metadata = {
            **pdf_meta,
            "file_name": doc_path.name,
            "file_size_bytes": doc_path.stat().st_size,
            "page_count": page_count,
            "text_density_chars_per_page": round(density, 2),
            "extraction_method": method,
        }

        return UnifiedDocument(
            source_path=str(doc_path),
            source_type="pdf",
            title=str(title),
            content=full_text,
            pages=pages,
            metadata=metadata,
            content_hash=content_hash,
            page_count=page_count,
            is_scanned=is_scanned,
            needs_ocr=needs_ocr,
            extraction_method=method,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{path.suffix}' – expected .pdf")

    def _extract(
        self, doc_path: Path
    ) -> tuple[list[PageContent], dict, str]:
        """
        Run extraction strategy and return (pages, pdf_meta, method_name).
        """
        pymupdf_pages: list[PageContent] = []
        pdfplumber_pages: list[PageContent] = []
        meta: dict = {}
        method = "unknown"

        # ---- Attempt 1: PyMuPDF ----
        if _FITZ_AVAILABLE:
            try:
                pymupdf_pages, meta = _extract_with_pymupdf(doc_path, self.password)
                method = "pymupdf"
            except PermissionError:
                raise
            except Exception as exc:
                logger.warning("PyMuPDF extraction failed for %s: %s", doc_path.name, exc)

        # ---- Attempt 2: pdfplumber (always for tables; sole strategy if PyMuPDF failed) ----
        if _PDFPLUMBER_AVAILABLE:
            try:
                pdfplumber_pages, plumber_meta = _extract_with_pdfplumber(doc_path, self.password)
                if not meta:
                    meta = plumber_meta
            except PermissionError:
                raise
            except Exception as exc:
                logger.warning("pdfplumber extraction failed for %s: %s", doc_path.name, exc)

        # ---- Decide final pages ----
        if pymupdf_pages and pdfplumber_pages and self.use_hybrid:
            pages = _merge_pages(pymupdf_pages, pdfplumber_pages)
            method = "hybrid"
        elif pymupdf_pages:
            pages = pymupdf_pages
            method = "pymupdf"
        elif pdfplumber_pages:
            pages = pdfplumber_pages
            method = "pdfplumber"
        else:
            raise RuntimeError(
                f"All extraction strategies failed for {doc_path}. "
                "Install PyMuPDF and/or pdfplumber, or route to an OCR service."
            )

        return pages, meta, method

    @staticmethod
    def _build_full_text(pages: list[PageContent]) -> str:
        """Concatenate page texts with clear page delimiters."""
        parts = []
        for page in pages:
            parts.append(f"--- Page {page.page_number} ---")
            parts.append(page.text)
            for table_idx, table in enumerate(page.tables, start=1):
                parts.append(f"[Table {table_idx}]")
                for row in table:
                    parts.append(" | ".join(row))
        return "\n".join(parts).strip()
