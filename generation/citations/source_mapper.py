"""
Source Mapper
=============
Enriches :class:`~citations.schemas.citation_result.Citation` objects with
document-level metadata (title, author, version, URL) retrieved from a
source registry or the chunk's own metadata payload.

Also deduplicates citations into a bibliography of
:class:`~citations.schemas.citation_result.Reference` objects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from citations.schemas.citation_result import Citation, Reference

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Source registry
# ------------------------------------------------------------------

@dataclass
class SourceRecord:
    """
    Document-level metadata registered by the ingestion pipeline.

    Fields are all optional – the mapper works with whatever is available.
    """
    doc_id: str
    source: str            # file name / display name
    url: Optional[str] = None
    author: str = ""
    version: str = ""
    title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class SourceRegistry:
    """
    In-memory registry mapping doc_id → SourceRecord.

    Typically populated at startup from the metadata store or from the
    :class:`~indexing.indexing.index_manager.IndexManifest`.
    """

    def __init__(self) -> None:
        self._records: dict[str, SourceRecord] = {}

    def register(self, record: SourceRecord) -> None:
        self._records[record.doc_id] = record
        logger.debug("SourceRegistry: registered doc_id='%s'.", record.doc_id)

    def register_many(self, records: list[SourceRecord]) -> None:
        for r in records:
            self.register(r)

    def get(self, doc_id: str) -> Optional[SourceRecord]:
        return self._records.get(doc_id)

    def from_chunk_metadata(self, chunk_meta: dict[str, Any]) -> Optional[SourceRecord]:
        """
        Build a transient SourceRecord from a chunk's metadata dict when
        the doc_id is not pre-registered.
        """
        doc_id = chunk_meta.get("doc_id", "")
        if not doc_id:
            return None
        return SourceRecord(
            doc_id=doc_id,
            source=chunk_meta.get("source")
                   or chunk_meta.get("parent_doc")
                   or chunk_meta.get("file_name", ""),
            url=chunk_meta.get("url"),
            author=str(chunk_meta.get("author", "")),
            version=str(chunk_meta.get("version", "")),
            title=str(chunk_meta.get("title", "")),
        )

    def __len__(self) -> int:
        return len(self._records)


# ------------------------------------------------------------------
# Deduplication key
# ------------------------------------------------------------------

def _ref_key(citation: Citation) -> str:
    """
    Two citations share a Reference when they point to the same source + page.
    """
    page = citation.page or 0
    return f"{citation.doc_id}::{citation.source}::{page}"


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class SourceMapper:
    """
    Enrich citations with document metadata and build a deduplicated
    bibliography of :class:`Reference` objects.

    Parameters
    ----------
    registry:
        Optional pre-populated :class:`SourceRegistry`.  When a citation's
        doc_id is not found in the registry, the mapper falls back to the
        citation's own Evidence metadata payload.
    """

    def __init__(self, registry: Optional[SourceRegistry] = None) -> None:
        self.registry = registry or SourceRegistry()

    # ------------------------------------------------------------------
    def build_references(self, citations: list[Citation]) -> list[Reference]:
        """
        Deduplicate citations into an ordered bibliography.

        Citations that point to the same (doc_id, source, page) share a
        Reference entry.  The bibliography is ordered by first appearance.

        Returns
        -------
        list[Reference]
        """
        seen: dict[str, Reference] = {}   # ref_key → Reference
        ordered: list[Reference] = []

        for citation in citations:
            key = _ref_key(citation)
            if key in seen:
                continue

            record = self._resolve_record(citation)
            ref = Reference(
                citation_id=citation.citation_id,
                source=record.source if record else citation.source,
                doc_id=citation.doc_id,
                chunk_id=citation.chunk_id,
                page=citation.page,
                section=citation.section,
                url=record.url if record else None,
                author=record.author if record else "",
            )
            seen[key] = ref
            ordered.append(ref)

        logger.info("SourceMapper: built %d references from %d citations.", len(ordered), len(citations))
        return ordered

    def enrich_citation(self, citation: Citation) -> Citation:
        """
        Return the same Citation with its evidence.source enriched from
        the registry when available (mutates in-place, returns self).
        """
        record = self._resolve_record(citation)
        if record and record.source:
            citation.evidence.source = record.source
        if record and record.url:
            citation.evidence.metadata["url"] = record.url
        if record and record.author:
            citation.evidence.metadata["author"] = record.author
        return citation

    def enrich_all(self, citations: list[Citation]) -> list[Citation]:
        return [self.enrich_citation(c) for c in citations]

    # ------------------------------------------------------------------
    def _resolve_record(self, citation: Citation) -> Optional[SourceRecord]:
        record = self.registry.get(citation.doc_id)
        if record:
            return record
        # Fallback: parse from evidence metadata
        return self.registry.from_chunk_metadata(
            {**citation.evidence.metadata, "doc_id": citation.doc_id,
             "source": citation.source, "parent_doc": citation.source}
        )
