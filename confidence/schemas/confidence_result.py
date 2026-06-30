"""
schemas/confidence_result.py

Pydantic schemas for the confidence scoring pipeline.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Decision(str, Enum):
    ANSWER = "answer"
    REFUSE = "refuse"
    ESCALATE = "escalate"   # optional third path for human review


class ScoreBreakdown(BaseModel):
    """Granular sub-scores that feed into the composite confidence score."""

    retrieval_score: float = Field(..., ge=0.0, le=1.0)
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    source_quality: float = Field(..., ge=0.0, le=1.0)
    freshness: float = Field(..., ge=0.0, le=1.0)

    model_config = {"frozen": True}


class ConfidenceWeights(BaseModel):
    """
    Configurable weights for the confidence formula.

    Weights must be non-negative and sum to 1.0.

    Default: retrieval=0.4, rerank=0.3, source_quality=0.2, freshness=0.1
    """

    retrieval: float = Field(0.4, ge=0.0, le=1.0)
    rerank: float = Field(0.3, ge=0.0, le=1.0)
    source_quality: float = Field(0.2, ge=0.0, le=1.0)
    freshness: float = Field(0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> "ConfidenceWeights":
        total = self.retrieval + self.rerank + self.source_quality + self.freshness
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Confidence weights must sum to 1.0, got {total:.6f}"
            )
        return self

    model_config = {"frozen": True}


class EvidenceItem(BaseModel):
    """A single piece of retrieved evidence submitted to the pipeline."""

    chunk_id: str
    text: str = Field(..., min_length=1)
    retrieval_score: float = Field(..., ge=0.0, le=1.0)
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    source: Optional[str] = None
    source_type: Optional[str] = Field(
        None,
        description="E.g. 'policy_doc', 'faq', 'web', 'internal_kb'",
    )
    published_at: Optional[str] = Field(
        None,
        description="ISO-8601 date string for freshness calculation",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("evidence text must not be blank")
        return v


class ConfidenceRequest(BaseModel):
    """Input to the confidence pipeline."""

    query: str = Field(..., min_length=1)
    evidence: list[EvidenceItem] = Field(..., min_length=1)
    weights: ConfidenceWeights = Field(default_factory=ConfidenceWeights)
    answer_threshold: float = Field(
        0.70,
        ge=0.0,
        le=1.0,
        description="Minimum confidence required to return an answer",
    )
    escalation_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Optional band below answer_threshold but above which the "
            "pipeline escalates for human review instead of refusing outright"
        ),
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v

    @model_validator(mode="after")
    def escalation_below_answer(self) -> "ConfidenceRequest":
        if (
            self.escalation_threshold is not None
            and self.escalation_threshold >= self.answer_threshold
        ):
            raise ValueError(
                "escalation_threshold must be strictly less than answer_threshold"
            )
        return self


class ConfidenceResult(BaseModel):
    """Full output of the confidence pipeline for a single query."""

    query: str
    retrieval_score: float = Field(..., ge=0.0, le=1.0)
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    source_quality: float = Field(..., ge=0.0, le=1.0)
    freshness: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    decision: Decision
    refusal_message: Optional[str] = Field(
        None,
        description="Set when decision is REFUSE or ESCALATE",
    )
    breakdown: ScoreBreakdown
    evidence_count: int = Field(..., ge=0)
    answer_threshold: float

    model_config = {"frozen": True}
