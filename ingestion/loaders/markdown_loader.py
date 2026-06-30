"""
Markdown Loader — parses .md and .mdx files into UnifiedDocument.
Preserves heading hierarchy as structured sections.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ingestion.schemas.document import (
    DocumentMetadata,
    DocumentType,
    UnifiedDocument,
)


class MarkdownLoader:
    """Loads Markdown/MDX files and converts them to UnifiedDocument."""

    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    def load(self, file_path: str | Path, metadata: dict | None = None) -> UnifiedDocument:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found: {file_path}")

        raw_text = path.read_text(encoding="utf-8")
        sections = self._extract_sections(raw_text)
        checksum = hashlib.sha256(raw_text.encode()).hexdigest()

        doc_meta = DocumentMetadata(
            title=path.stem,
            file_path=str(path.resolve()),
            file_size_bytes=path.stat().st_size,
            **(metadata or {}),
        )

        return UnifiedDocument(
            doc_type=DocumentType.MARKDOWN,
            raw_text=raw_text,
            sections=sections,
            metadata=doc_meta,
            checksum=checksum,
        )

    def _extract_sections(self, text: str) -> list[dict]:
        """Split markdown into sections by headings."""
        sections = []
        matches = list(self.HEADING_PATTERN.finditer(text))

        for i, match in enumerate(matches):
            level = len(match.group(1))
            heading = match.group(2).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end].strip()

            sections.append({
                "heading": heading,
                "level": level,
                "content": content,
                "char_start": match.start(),
                "char_end": end,
            })

        return sections
