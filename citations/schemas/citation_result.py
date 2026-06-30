"""
Citation Schemas
================
Canonical data contracts for every object produced and consumed by the
citation engine.  All pipeline stages share these types so components
are freely composable.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional


# ------------------------------------------------------------------
# Enums
# ------------------------------------------------------------------

class CitationStatus(Enum):
    VERIFIED   = auto()   # claim grounded in cited chunk
    PARTIAL    = auto()   # claim partially supported
    UNVERIFIED = auto()   # no matching evidence found
    CONFLICTING = auto()  # evidence contradicts the claim


class ConfidenceLevel(Enum):
    HIGH   = "high"     # similarity ≥ 0.85
    MEDIUM = "medium"   # similarity 0.65–0.85
    LOW    = "low"      # similarity < 0.65


def _confidence_from_score(score: float) -> ConfidenceLevel:
    if score >= 0.85:
        return ConfidenceLevel.HIGH
    if score >= 0.65:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


# ------------------------------------------------------------------
# Core atomic types
# ------------------------------------------------------------------

def _cit_id() -> str:
    return "cit_" + uuid.uuid4().hex[:12]


@dataclass
class Claim:
    """
    A single factual assertion extracted from a generated answer.

    Fields
    ------
    claim_id:   Stable identifier (auto-generated).
    text:       The verbatim claim sentence / phrase.
    start_char: Character offset of the claim in the generated answer.
    end_char:   End offset.
    answer_idx: Index of the sentence within the answer (0-based).
    """
    text: str
    start_char: int = 0
    end_char: int = 0
    answer_idx: int = 0
    claim_id: str = field(default_factory=lambda: "claim_" + uuid.uuid4().hex[:10])

    def __len__(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict:
        return {
            "claim_id":   self.claim_id,
            "text":       self.text,
            "start_char": self.start_char,
            "end_char":   self.end_char,
            "answer_idx": self.answer_idx,
        }


@dataclass
class Evidence:
    """
    A retrieved chunk that potentially supports one or more claims.

    Fields
    ------
    chunk_id:     Matches the indexed Chunk.chunk_id.
    doc_id:       Source document identifier.
    source:       Human-readable file name / URL.
    text:         The chunk text.
    page_number:  Page number (1-based) if available.
    section:      Section heading the chunk belongs to.
    similarity:   Semantic similarity to the claim (0–1).
    token_count:  Approximate token count.
    """
    chunk_id: str
    doc_id: str
    source: str
    text: str
    page_number: Optional[int] = None
    section: str = ""
    similarity: float = 0.0
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> ConfidenceLevel:
        return _confidence_from_score(self.similarity)

    def to_dict(self) -> dict:
        return {
            "chunk_id":    self.chunk_id,
            "doc_id":      self.doc_id,
            "source":      self.source,
            "text":        self.text[:500],   # truncate for serialisation
            "page_number": self.page_number,
            "section":     self.section,
            "similarity":  round(self.similarity, 4),
            "confidence":  self.confidence.value,
        }


# ------------------------------------------------------------------
# Citation (claim ↔ evidence mapping)
# ------------------------------------------------------------------

@dataclass
class Citation:
    """
    Maps a single :class:`Claim` to its best supporting :class:`Evidence`.

    Fields
    ------
    citation_id:  Unique citation reference (e.g. used for inline markers).
    claim:        The claim being cited.
    evidence:     The supporting chunk.
    doc_id:       Denormalised for quick lookup.
    chunk_id:     Denormalised.
    source:       File name / URL.
    page:         Page number (None if not applicable).
    section:      Section heading.
    similarity:   Evidence-to-claim similarity score.
    status:       Verification status.
    inline_marker: Formatted marker string, e.g. ``[HR Policy.pdf p.17]``.
    """
    claim: Claim
    evidence: Evidence
    citation_id: str = field(default_factory=_cit_id)
    status: CitationStatus = CitationStatus.VERIFIED
    inline_marker: str = ""

    # Denormalised for fast access
    @property
    def doc_id(self) -> str:
        return self.evidence.doc_id

    @property
    def chunk_id(self) -> str:
        return self.evidence.chunk_id

    @property
    def source(self) -> str:
        return self.evidence.source

    @property
    def page(self) -> Optional[int]:
        return self.evidence.page_number

    @property
    def section(self) -> str:
        return self.evidence.section

    @property
    def similarity(self) -> float:
        return self.evidence.similarity

    @property
    def confidence(self) -> ConfidenceLevel:
        return self.evidence.confidence

    def to_dict(self) -> dict:
        return {
            "citation_id":    self.citation_id,
            "claim":          self.claim.to_dict(),
            "doc_id":         self.doc_id,
            "chunk_id":       self.chunk_id,
            "source":         self.source,
            "page":           self.page,
            "section":        self.section,
            "similarity":     round(self.similarity, 4),
            "confidence":     self.confidence.value,
            "status":         self.status.name,
            "inline_marker":  self.inline_marker,
        }


# ------------------------------------------------------------------
# Reference (bibliography entry)
# ------------------------------------------------------------------

@dataclass
class Reference:
    """
    A deduplicated bibliography entry (one per unique source + page).

    Multiple citations can resolve to the same Reference when several
    claims come from the same page.
    """
    citation_id: str
    source: str
    chunk_id: str
    doc_id: str
    page: Optional[int] = None
    section: str = ""
    url: Optional[str] = None
    author: str = ""
    accessed_at: float = field(default_factory=time.time)

    @property
    def label(self) -> str:
        """Short human-readable label for footnotes."""
        base = self.source
        if self.page:
            return f"{base} p.{self.page}"
        if self.section:
            return f"{base} § {self.section}"
        return base

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "source":      self.source,
            "doc_id":      self.doc_id,
            "chunk_id":    self.chunk_id,
            "page":        self.page,
            "section":     self.section,
            "url":         self.url,
            "author":      self.author,
            "label":       self.label,
        }


# ------------------------------------------------------------------
# Validation result
# ------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Output of the citation validator for a single Citation.
    """
    citation_id: str
    claim_text: str
    evidence_text: str
    similarity: float
    status: CitationStatus
    confidence: ConfidenceLevel
    faithfulness_score: Optional[float] = None    # Ragas / DeepEval score
    issues: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.status in (CitationStatus.VERIFIED, CitationStatus.PARTIAL)

    def to_dict(self) -> dict:
        return {
            "citation_id":       self.citation_id,
            "status":            self.status.name,
            "confidence":        self.confidence.value,
            "similarity":        round(self.similarity, 4),
            "faithfulness_score": self.faithfulness_score,
            "is_valid":          self.is_valid,
            "issues":            self.issues,
        }


# ------------------------------------------------------------------
# Full pipeline output
# ------------------------------------------------------------------

@dataclass
class CitationResult:
    """
    Complete output of the citation pipeline for one generated answer.

    Fields
    ------
    answer:             The original generated answer text.
    cited_answer:       Answer with inline citation markers inserted.
    citations:          All claim→evidence mappings.
    references:         Deduplicated bibliography.
    validation_results: Per-citation validation outcomes.
    uncited_claims:     Claims for which no evidence was found.
    coverage_score:     Fraction of claims that have at least one citation.
    faithfulness_score: Mean faithfulness across verified citations.
    """
    answer: str
    cited_answer: str
    citations: list[Citation]
    references: list[Reference]
    validation_results: list[ValidationResult] = field(default_factory=list)
    uncited_claims: list[Claim] = field(default_factory=list)
    processing_time_ms: float = 0.0

    @property
    def coverage_score(self) -> float:
        total = len(self.citations) + len(self.uncited_claims)
        return len(self.citations) / total if total else 0.0

    @property
    def faithfulness_score(self) -> Optional[float]:
        scores = [
            v.faithfulness_score
            for v in self.validation_results
            if v.faithfulness_score is not None
        ]
        return round(sum(scores) / len(scores), 4) if scores else None

    def to_dict(self) -> dict:
        return {
            "answer":             self.answer,
            "cited_answer":       self.cited_answer,
            "citation_count":     len(self.citations),
            "reference_count":    len(self.references),
            "uncited_claim_count": len(self.uncited_claims),
            "coverage_score":     round(self.coverage_score, 4),
            "faithfulness_score": self.faithfulness_score,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "citations":          [c.to_dict() for c in self.citations],
            "references":         [r.to_dict() for r in self.references],
            "validation_results": [v.to_dict() for v in self.validation_results],
            "uncited_claims":     [c.to_dict() for c in self.uncited_claims],
        }
