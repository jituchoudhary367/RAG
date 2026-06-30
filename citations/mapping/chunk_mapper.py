"""
Chunk Mapper
============
Resolves (Claim, Evidence) pairs into fully-formed
:class:`~citations.schemas.citation_result.Citation` objects and assigns
sequential citation IDs that are stable within a single pipeline run.

Responsibilities
----------------
  • Deduplicate: if two claims map to the same chunk, they share a citation
    ID while each claim keeps its own marker.
  • Handle missing evidence: claims without evidence become uncited.
  • Assign inline markers in the format expected by the formatting layer
    (e.g. ``[1]`` or ``[HR Policy.pdf p.17]``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from citations.schemas.citation_result import (
    Citation,
    CitationStatus,
    Claim,
    Evidence,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class ChunkMapperConfig:
    marker_style: str = "document"   # "numeric" → [1] | "document" → [Source p.N]
    deduplicate_chunks: bool = True   # same chunk_id → same citation_id
    verified_threshold: float = 0.75  # similarity above which → VERIFIED
    partial_threshold: float = 0.45   # between partial and verified → PARTIAL


# ------------------------------------------------------------------
# Marker builders
# ------------------------------------------------------------------

def _numeric_marker(n: int) -> str:
    return f"[{n}]"


def _document_marker(evidence: Evidence) -> str:
    source = evidence.source or "Unknown"
    if evidence.page_number:
        return f"[{source} p.{evidence.page_number}]"
    if evidence.section:
        return f"[{source} § {evidence.section[:40]}]"
    return f"[{source}]"


def _build_marker(
    style: str,
    sequence_n: int,
    evidence: Evidence,
) -> str:
    if style == "numeric":
        return _numeric_marker(sequence_n)
    return _document_marker(evidence)


# ------------------------------------------------------------------
# Status assignment
# ------------------------------------------------------------------

def _assign_status(
    similarity: float,
    verified_thresh: float,
    partial_thresh: float,
) -> CitationStatus:
    if similarity >= verified_thresh:
        return CitationStatus.VERIFIED
    if similarity >= partial_thresh:
        return CitationStatus.PARTIAL
    return CitationStatus.UNVERIFIED


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class ChunkMapper:
    """
    Convert (Claim, Evidence) pairs into :class:`Citation` objects.

    Parameters
    ----------
    config: :class:`ChunkMapperConfig`
    """

    def __init__(self, config: Optional[ChunkMapperConfig] = None) -> None:
        self.cfg = config or ChunkMapperConfig()

    # ------------------------------------------------------------------
    def map(
        self,
        claims: list[Claim],
        evidence_map: dict[str, Optional[Evidence]],
    ) -> tuple[list[Citation], list[Claim]]:
        """
        Build Citation objects and return uncited claims separately.

        Parameters
        ----------
        claims:       Ordered list of :class:`Claim` objects.
        evidence_map: ``{claim_id → Evidence | None}`` from EvidenceExtractor.

        Returns
        -------
        (citations, uncited_claims)
        """
        cfg = self.cfg
        citations: list[Citation] = []
        uncited: list[Claim] = []

        # chunk_id → citation_id cache for deduplication
        chunk_to_cit_id: dict[str, str] = {}
        chunk_to_marker: dict[str, str] = {}
        sequence_n = 0

        for claim in claims:
            evidence = evidence_map.get(claim.claim_id)

            if evidence is None:
                uncited.append(claim)
                logger.debug("No evidence for claim '%s'.", claim.claim_id)
                continue

            # Deduplication: reuse an existing citation_id for the same chunk
            existing_cit_id = (
                chunk_to_cit_id.get(evidence.chunk_id)
                if cfg.deduplicate_chunks
                else None
            )

            if existing_cit_id:
                # Find the prior citation to clone its ID/marker
                prior = next(
                    (c for c in citations if c.citation_id == existing_cit_id), None
                )
                citation_id = existing_cit_id
                marker = chunk_to_marker.get(evidence.chunk_id, "")
                status = prior.status if prior else CitationStatus.VERIFIED
            else:
                sequence_n += 1
                citation_id = f"cit_{sequence_n:03d}"
                marker = _build_marker(cfg.marker_style, sequence_n, evidence)
                status = _assign_status(
                    evidence.similarity,
                    cfg.verified_threshold,
                    cfg.partial_threshold,
                )
                chunk_to_cit_id[evidence.chunk_id] = citation_id
                chunk_to_marker[evidence.chunk_id] = marker

            citation = Citation(
                claim=claim,
                evidence=evidence,
                citation_id=citation_id,
                status=status,
                inline_marker=marker,
            )
            citations.append(citation)

        logger.info(
            "ChunkMapper: %d citations, %d uncited claims.",
            len(citations), len(uncited),
        )
        return citations, uncited
