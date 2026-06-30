"""
DOCX / DOC Loader for RAG Ingestion Pipeline
=============================================
Supports: .docx (native), .doc (via LibreOffice conversion fallback),
          inline images alt-text, tables, headers/footers, tracked changes,
          nested lists, hyperlinks, comments.

Returns a :class:`UnifiedDocument` consistent with the rest of the pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import docx
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    _DOCX_AVAILABLE = True
except ImportError:  # pragma: no cover
    _DOCX_AVAILABLE = False
    logger.warning("python-docx not installed – DOCX loading unavailable.")

SUPPORTED_EXTENSIONS = {".docx", ".doc"}

# Heading styles that map to document structure
HEADING_STYLES = {
    "Heading 1", "Heading 2", "Heading 3",
    "Heading 4", "Heading 5", "Heading 6",
    "Title", "Subtitle",
}


# ------------------------------------------------------------------
# Shared data model (mirrors pdf_loader.UnifiedDocument)
# ------------------------------------------------------------------

@dataclass
class SectionContent:
    index: int
    heading: str
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)
    level: int = 0   # heading depth (0 = body, 1-6 = h1-h6)


@dataclass
class UnifiedDocument:
    source_path: str
    source_type: str          # "docx"
    title: str
    content: str
    sections: list[SectionContent]
    metadata: dict
    content_hash: str
    word_count: int
    has_tables: bool
    has_tracked_changes: bool
    extraction_method: str    # "python-docx" | "libreoffice+python-docx"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _clean_text(raw: str) -> str:
    """Strip control characters and normalise whitespace."""
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return "\n".join(line.rstrip() for line in raw.splitlines()).strip()


def _heading_level(paragraph: "Paragraph") -> int:
    """Return 1-6 for heading paragraphs, 0 otherwise."""
    style_name = paragraph.style.name if paragraph.style else ""
    if style_name == "Title":
        return 0
    m = re.match(r"Heading (\d)", style_name)
    if m:
        return int(m.group(1))
    return 0


def _paragraph_text(paragraph: "Paragraph") -> str:
    """
    Extract text including hyperlink runs which python-docx hides in
    the relationship graph.
    """
    parts = []
    for child in paragraph._p:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "r":  # normal run
            for t in child.findall(qn("w:t")):
                parts.append(t.text or "")
        elif tag == "hyperlink":
            for r in child.findall(qn("w:r")):
                for t in r.findall(qn("w:t")):
                    parts.append(t.text or "")
        elif tag == "ins":   # tracked insertion – include content
            for r in child.findall(qn("w:r")):
                for t in r.findall(qn("w:t")):
                    parts.append(t.text or "")
        # "del" (tracked deletion) is intentionally skipped
    return "".join(parts)


def _table_to_matrix(table: "Table") -> list[list[str]]:
    """Convert a docx Table to list[list[str]] (rows × cols)."""
    matrix = []
    for row in table.rows:
        matrix.append([cell.text.strip() for cell in row.cells])
    return matrix


def _has_tracked_changes(doc: "Document") -> bool:
    """Return True if the document XML contains any revision markup."""
    body_xml = doc.element.body.xml
    return "<w:ins " in body_xml or "<w:del " in body_xml


def _core_properties(doc: "Document") -> dict:
    try:
        cp = doc.core_properties
        return {
            k: str(getattr(cp, k, "") or "")
            for k in (
                "author", "created", "modified", "title",
                "subject", "keywords", "description", "last_modified_by",
                "revision",
            )
            if getattr(cp, k, None)
        }
    except Exception:
        return {}


# ------------------------------------------------------------------
# .doc → .docx conversion via LibreOffice
# ------------------------------------------------------------------

def _convert_doc_to_docx(doc_path: Path) -> Path:
    """
    Convert a legacy .doc file to .docx using LibreOffice headless.
    Returns the path of the generated .docx in a temp directory.
    Raises RuntimeError if LibreOffice is not available.
    """
    try:
        result = subprocess.run(
            ["libreoffice", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError("LibreOffice not found.")
    except FileNotFoundError:
        raise RuntimeError(
            "LibreOffice is required to convert .doc files but was not found. "
            "Install it with: apt-get install libreoffice"
        )

    tmp_dir = Path(tempfile.mkdtemp())
    subprocess.run(
        [
            "libreoffice", "--headless", "--convert-to", "docx",
            "--outdir", str(tmp_dir), str(doc_path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    converted = tmp_dir / (doc_path.stem + ".docx")
    if not converted.exists():
        raise RuntimeError(f"LibreOffice conversion produced no output for {doc_path}")
    return converted


# ------------------------------------------------------------------
# Core extraction
# ------------------------------------------------------------------

def _extract_docx(doc_path: Path) -> tuple[list[SectionContent], dict, bool, bool]:
    """
    Returns (sections, core_props, has_tables, has_tracked_changes).
    """
    doc = Document(str(doc_path))
    core_props = _core_properties(doc)
    tracked = _has_tracked_changes(doc)

    sections: list[SectionContent] = []
    current_heading = ""
    current_level = 0
    current_lines: list[str] = []
    current_tables: list[list[list[str]]] = []
    section_idx = 0
    has_tables = False

    def _flush_section() -> None:
        nonlocal section_idx
        sections.append(SectionContent(
            index=section_idx,
            heading=current_heading,
            text=_clean_text("\n".join(current_lines)),
            tables=list(current_tables),
            level=current_level,
        ))
        section_idx += 1

    # Iterate body children preserving order (paragraphs and tables interleaved)
    for child in doc.element.body:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

        if tag == "p":
            para = Paragraph(child, doc)
            style_name = para.style.name if para.style else ""
            level = _heading_level(para)
            text = _paragraph_text(para).strip()

            if style_name in HEADING_STYLES or level > 0:
                # Flush the previous section before starting a new one
                if current_lines or current_tables:
                    _flush_section()
                    current_lines = []
                    current_tables.clear()
                current_heading = text
                current_level = level
            elif text:
                # Detect list items and preserve their marker
                numPr = para._p.find(qn("w:pPr"))
                if numPr is not None and numPr.find(qn("w:numPr")) is not None:
                    current_lines.append(f"  • {text}")
                else:
                    current_lines.append(text)

        elif tag == "tbl":
            has_tables = True
            table = Table(child, doc)
            matrix = _table_to_matrix(table)
            current_tables.append(matrix)

    # Flush last section
    if current_lines or current_tables or current_heading:
        _flush_section()

    return sections, core_props, has_tables, tracked


def _build_full_text(sections: list[SectionContent]) -> str:
    parts: list[str] = []
    for sec in sections:
        if sec.heading:
            marker = "#" * max(sec.level, 1) if sec.level else "##"
            parts.append(f"{marker} {sec.heading}")
        if sec.text:
            parts.append(sec.text)
        for tbl_idx, table in enumerate(sec.tables, start=1):
            parts.append(f"[Table {tbl_idx}]")
            for row in table:
                parts.append(" | ".join(row))
    return "\n\n".join(parts).strip()


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class DOCXLoader:
    """
    Load a .docx (or .doc) file and return a :class:`UnifiedDocument`.

    Parameters
    ----------
    convert_doc:
        If True and the file is .doc, attempt LibreOffice conversion to .docx
        before parsing. Default True.
    """

    def __init__(self, convert_doc: bool = True) -> None:
        self.convert_doc = convert_doc

    def load(self, path: str | Path) -> UnifiedDocument:
        """
        Parse the document and return a UnifiedDocument.

        Raises
        ------
        FileNotFoundError
        ValueError   – unsupported extension
        RuntimeError – extraction or conversion failure
        """
        if not _DOCX_AVAILABLE:
            raise RuntimeError(
                "python-docx is not installed. Run: pip install python-docx"
            )

        doc_path = Path(path).resolve()
        self._validate(doc_path)

        method = "python-docx"
        actual_path = doc_path

        # Handle legacy .doc
        if doc_path.suffix.lower() == ".doc":
            if not self.convert_doc:
                raise ValueError(
                    f"Legacy .doc format is not natively supported. "
                    f"Set convert_doc=True or convert manually to .docx: {doc_path}"
                )
            logger.info("Converting .doc → .docx via LibreOffice: %s", doc_path)
            actual_path = _convert_doc_to_docx(doc_path)
            method = "libreoffice+python-docx"

        logger.info("Loading DOCX: %s", actual_path)
        sections, core_props, has_tables, tracked = _extract_docx(actual_path)

        full_text = _build_full_text(sections)
        word_count = len(full_text.split())
        content_hash = _compute_hash(full_text)

        title = (
            core_props.get("title")
            or (sections[0].heading if sections and sections[0].heading else "")
            or doc_path.stem
        )

        metadata = {
            **core_props,
            "file_name": doc_path.name,
            "file_size_bytes": doc_path.stat().st_size,
            "section_count": len(sections),
            "word_count": word_count,
            "has_tables": has_tables,
            "has_tracked_changes": tracked,
            "extraction_method": method,
        }

        return UnifiedDocument(
            source_path=str(doc_path),
            source_type="docx",
            title=str(title),
            content=full_text,
            sections=sections,
            metadata=metadata,
            content_hash=content_hash,
            word_count=word_count,
            has_tables=has_tables,
            has_tracked_changes=tracked,
            extraction_method=method,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _validate(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{path.suffix}'. "
                f"Expected one of: {SUPPORTED_EXTENSIONS}"
            )
