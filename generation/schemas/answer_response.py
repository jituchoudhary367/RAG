"""
answer_response.py
------------------
Pydantic schemas that define every structured object flowing through the
constrained generation pipeline.

These are the single source of truth consumed by:
  - prompt builders       (to embed JSON schema examples)
  - output parsers        (to validate LLM responses)
  - citation builders     (to annotate answers)
  - the pipeline layer    (to return a typed final response)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class GenerationStatus(str, Enum):
    SUCCESS = "success"
    REFUSAL = "refusal"       # model answered "I don't know"
    PARSE_ERROR = "parse_error"
    VALIDATION_ERROR = "validation_error"
    TIMEOUT = "timeout"


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """Pointer to the exact chunk that supports a claim in the answer."""

    doc_id: str = Field(..., description="Parent document identifier")
    chunk_id: str = Field(..., description="Specific chunk within the document")
    source: Optional[str] = Field(None, description="Human-readable filename / URL")
    relevance_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Retrieval score of this chunk"
    )
    snippet: Optional[str] = Field(
        None,
        max_length=300,
        description="Short verbatim excerpt from the chunk that supports the answer",
    )

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Raw LLM output (before citation enrichment)
# ---------------------------------------------------------------------------


class RawLLMOutput(BaseModel):
    """
    Minimal schema the LLM must produce.

    The model is instructed to emit exactly this structure as JSON.
    Citation enrichment is applied downstream by :mod:`citation_builder`.
    """

    answer: str = Field(
        ...,
        min_length=1,
        description="The grounded answer derived solely from provided context.",
    )
    citations: List[Dict[str, str]] = Field(
        default_factory=list,
        description='List of {"doc_id": "...", "chunk_id": "..."} objects.',
    )

    @field_validator("citations")
    @classmethod
    def _validate_citation_keys(
        cls, v: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        for i, c in enumerate(v):
            if "doc_id" not in c or "chunk_id" not in c:
                raise ValueError(
                    f"Citation at index {i} must have 'doc_id' and 'chunk_id'."
                )
        return v

    @property
    def is_refusal(self) -> bool:
        """True when the model signalled it could not find the answer."""
        marker = "i don't know based on the provided documents"
        return marker in self.answer.lower()


# ---------------------------------------------------------------------------
# Enriched / final response
# ---------------------------------------------------------------------------


class AnswerResponse(BaseModel):
    """
    Final structured response returned to the caller.

    Extends :class:`RawLLMOutput` with enriched citations, confidence
    signals, and pipeline provenance.
    """

    answer: str = Field(..., description="Grounded, validated answer text.")
    citations: List[Citation] = Field(default_factory=list)
    confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Aggregated retrieval confidence score."
    )
    confidence_level: ConfidenceLevel = ConfidenceLevel.UNKNOWN
    status: GenerationStatus = GenerationStatus.SUCCESS

    # Provenance
    model_id: Optional[str] = Field(None, description="LLM model identifier used.")
    prompt_tokens: Optional[int] = Field(None, ge=0)
    completion_tokens: Optional[int] = Field(None, ge=0)
    latency_ms: Optional[float] = Field(None, ge=0.0)

    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _infer_confidence_level(self) -> "AnswerResponse":
        if self.confidence is None:
            return self
        if self.confidence >= 0.8:
            self.confidence_level = ConfidenceLevel.HIGH
        elif self.confidence >= 0.5:
            self.confidence_level = ConfidenceLevel.MEDIUM
        else:
            self.confidence_level = ConfidenceLevel.LOW
        return self

    @property
    def is_refusal(self) -> bool:
        return self.status == GenerationStatus.REFUSAL
