"""
retrieval_result.py
-------------------
Pydantic schemas for all retrieval pipeline data structures.
Provides type-safe, serialisable containers used across sparse,
dense, fusion, and reranking stages.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RetrievalSource(str, Enum):
    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID = "hybrid"
    RERANKED = "reranked"


# ---------------------------------------------------------------------------
# Core result
# ---------------------------------------------------------------------------


class RetrievalResult(BaseModel):
    """Single retrieved chunk with provenance scores."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    doc_id: str = Field(..., description="Parent document identifier")
    text: str = Field(..., description="Raw chunk text")
    source: str = Field(..., description="Origin file/source name (e.g. Policy.pdf)")

    # Stage scores – all optional; populated as the pipeline progresses
    bm25_score: Optional[float] = Field(None, ge=0.0, description="BM25 relevance score")
    vector_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Cosine similarity score")
    rrf_score: Optional[float] = Field(None, ge=0.0, description="Reciprocal Rank Fusion score")
    final_score: Optional[float] = Field(None, ge=0.0, description="Score after fusion / reranking")

    # Rank positions from individual retrievers (1-based; None = not retrieved by that stage)
    bm25_rank: Optional[int] = Field(None, ge=1)
    vector_rank: Optional[int] = Field(None, ge=1)

    retrieval_source: RetrievalSource = RetrievalSource.HYBRID

    # Arbitrary metadata (page number, section, chunk index, …)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _at_least_one_score(self) -> "RetrievalResult":
        scores = [self.bm25_score, self.vector_score, self.rrf_score, self.final_score]
        if all(s is None for s in scores):
            raise ValueError("At least one score field must be set.")
        return self


# ---------------------------------------------------------------------------
# Query representation
# ---------------------------------------------------------------------------


class ProcessedQuery(BaseModel):
    """Enriched query after pre-processing and optional expansion."""

    original: str = Field(..., min_length=1)
    normalised: str = Field(..., min_length=1)
    tokens: List[str] = Field(default_factory=list)
    expanded_terms: List[str] = Field(default_factory=list)
    embedding: Optional[List[float]] = Field(
        None, description="Dense embedding vector; populated lazily"
    )

    @property
    def effective_text(self) -> str:
        """Returns expanded query text when terms were added, else normalised."""
        if self.expanded_terms:
            return self.normalised + " " + " ".join(self.expanded_terms)
        return self.normalised


# ---------------------------------------------------------------------------
# Pipeline response
# ---------------------------------------------------------------------------


class RetrievalResponse(BaseModel):
    """Top-level response returned by the hybrid retrieval pipeline."""

    query: ProcessedQuery
    results: List[RetrievalResult] = Field(default_factory=list)
    total_candidates: int = Field(0, ge=0)
    top_k: int = Field(..., ge=1)
    fusion_method: str = Field("rrf", description="rrf | weighted")

    @property
    def context_text(self) -> str:
        """Concatenated chunk texts ready to be injected into an LLM prompt."""
        return "\n\n---\n\n".join(r.text for r in self.results)
