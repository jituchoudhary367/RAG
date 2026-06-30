"""
schemas/rerank_result.py

Pydantic schemas for reranking pipeline inputs and outputs.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class RerankerType(str, Enum):
    BGE = "bge"
    COHERE = "cohere"
    VOYAGE = "voyage"


class ChunkInput(BaseModel):
    """A single retrieved chunk to be reranked."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    text: str = Field(..., min_length=1, description="The chunk text content")
    retrieval_score: float = Field(
        ..., ge=0.0, le=1.0, description="Score from retrieval stage (normalised)"
    )
    source: Optional[str] = Field(None, description="Source document or file name")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary metadata propagated from retrieval"
    )

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("chunk text must not be blank")
        return v


class RerankResult(BaseModel):
    """Fully scored and ranked result for a single chunk."""

    query: str = Field(..., description="The user query used for reranking")
    chunk_id: str
    text: str
    retrieval_score: float = Field(..., ge=0.0, le=1.0)
    rerank_score: float = Field(
        ..., ge=0.0, le=1.0, description="Normalised cross-encoder relevance score"
    )
    rank: int = Field(..., ge=1, description="1-based rank after reranking")
    source: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}


class RerankerRequest(BaseModel):
    """Full request payload for the reranking pipeline."""

    query: str = Field(..., min_length=1, description="User query string")
    chunks: list[ChunkInput] = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, description="Number of top results to return")
    reranker: RerankerType = Field(
        RerankerType.BGE, description="Which reranker backend to use"
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v

    @model_validator(mode="after")
    def top_k_le_chunks(self) -> "RerankerRequest":
        if self.top_k > len(self.chunks):
            object.__setattr__(self, "top_k", len(self.chunks))
        return self


class RerankerResponse(BaseModel):
    """Full response from the reranking pipeline."""

    query: str
    results: list[RerankResult]
    reranker_used: RerankerType
    total_chunks_received: int
    total_chunks_returned: int

    model_config = {"frozen": True}
