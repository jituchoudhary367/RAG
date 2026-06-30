"""
Unified Document Schema — the canonical output of all loaders.
Every loader must produce a UnifiedDocument instance.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    MARKDOWN = "markdown"
    EMAIL = "email"
    CONFLUENCE = "confluence"
    SHAREPOINT = "sharepoint"
    DATABASE = "database"
    UNKNOWN = "unknown"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentMetadata(BaseModel):
    """Extensible metadata attached to every ingested document."""

    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    version: str = "v1"
    author: str = ""
    source_url: str = ""
    file_path: str = ""
    file_size_bytes: int = 0
    page_count: int = 0
    language: str = "en"
    workspace: str = "default"
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    extra: dict[str, Any] = Field(default_factory=dict)


class UnifiedDocument(BaseModel):
    """
    Canonical document representation produced by all loaders.
    The raw text, structured sections, and metadata are stored here
    before being passed to the chunking pipeline.
    """

    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_type: DocumentType = DocumentType.UNKNOWN
    status: DocumentStatus = DocumentStatus.PENDING
    raw_text: str = ""
    sections: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    images: list[dict[str, Any]] = Field(default_factory=list)
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    checksum: str = ""

    class Config:
        use_enum_values = True
