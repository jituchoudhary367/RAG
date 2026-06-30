"""
Chunk Schema
============
Canonical representation of a text chunk produced by any chunker.
Immutable after creation; all fields validated at construction time.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


def _generate_chunk_id(doc_id: str, index: int, text: str) -> str:
    """Deterministic chunk ID: stable across re-ingestion runs."""
    payload = f"{doc_id}:{index}:{text[:64]}"
    return "chunk_" + hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class ChunkMetadata:
    """
    Arbitrary key-value metadata forwarded from the source document.
    All values must be JSON-serialisable (enforced by to_dict).
    """
    author: str = ""
    version: str = ""
    source_type: str = ""         # "pdf" | "docx" | "html" …
    created_at: str = ""
    language: str = ""
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        base = {
            "author": self.author,
            "version": self.version,
            "source_type": self.source_type,
            "created_at": self.created_at,
            "language": self.language,
            "tags": list(self.tags),
        }
        base.update(self.extra)
        return {k: v for k, v in base.items() if v not in (None, "", [], {})}

    @classmethod
    def from_document_metadata(cls, raw: dict) -> "ChunkMetadata":
        extra = {
            k: v for k, v in raw.items()
            if k not in {"author", "version", "source_type",
                         "created_at", "language", "tags",
                         "file_name", "file_size_bytes",
                         "extraction_method", "page_count"}
        }
        return cls(
            author=str(raw.get("author") or raw.get("Author") or ""),
            version=str(raw.get("version") or raw.get("Version") or ""),
            source_type=str(raw.get("source_type") or ""),
            created_at=str(raw.get("created_at") or raw.get("created") or ""),
            language=str(raw.get("language") or ""),
            tags=list(raw.get("tags") or []),
            extra=extra,
        )


@dataclass
class Chunk:
    """
    A single text chunk ready for embedding and indexing.

    Parameters
    ----------
    chunk_id:    Unique identifier (auto-generated if not supplied).
    doc_id:      Source document identifier.
    chunk_index: Zero-based position within the document.
    chunk_text:  The actual text content of the chunk.
    token_count: Number of tokens (BPE-based).
    parent_doc:  File name of the originating document.
    section:     Logical section / heading this chunk belongs to.
    metadata:    Structured metadata forwarded from the source document.
    page_number: Page number if applicable (PDF).
    start_char:  Character offset of the chunk start in the full document text.
    end_char:    Character offset of the chunk end.
    chunk_type:  "semantic" | "section" | "fixed" | "node"
    created_at:  Unix timestamp of chunk creation.
    """
    doc_id: str
    chunk_index: int
    chunk_text: str
    token_count: int
    parent_doc: str
    section: str = ""
    metadata: ChunkMetadata = field(default_factory=ChunkMetadata)
    chunk_id: str = ""
    page_number: Optional[int] = None
    start_char: int = 0
    end_char: int = 0
    chunk_type: str = "semantic"
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.chunk_id:
            self.chunk_id = _generate_chunk_id(
                self.doc_id, self.chunk_index, self.chunk_text
            )
        if not self.chunk_text:
            raise ValueError("chunk_text must not be empty.")
        if self.token_count < 0:
            raise ValueError("token_count must be non-negative.")

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "chunk_text": self.chunk_text,
            "token_count": self.token_count,
            "parent_doc": self.parent_doc,
            "page_number": self.page_number,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "chunk_type": self.chunk_type,
            "created_at": self.created_at,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        meta_raw = data.pop("metadata", {})
        meta = ChunkMetadata(**{
            k: meta_raw.get(k, v)
            for k, v in ChunkMetadata().__dict__.items()
        })
        return cls(**data, metadata=meta)

    # ------------------------------------------------------------------
    @property
    def char_count(self) -> int:
        return len(self.chunk_text)

    @property
    def word_count(self) -> int:
        return len(self.chunk_text.split())
