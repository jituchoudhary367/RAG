"""
evaluation_result.py
--------------------
Pydantic schemas for every typed object produced by the evaluation
pipeline.  These are the single source of truth consumed by metric
calculators, the report builder, and the dashboard.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EvaluationStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"


class MetricTier(str, Enum):
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    END_TO_END = "end_to_end"


# ---------------------------------------------------------------------------
# Per-query scores
# ---------------------------------------------------------------------------


class RetrievalScores(BaseModel):
    """Retrieval metric scores for a single query."""

    recall_at_k: Optional[float] = Field(None, ge=0.0, le=1.0)
    mrr: Optional[float] = Field(None, ge=0.0, le=1.0)
    ndcg: Optional[float] = Field(None, ge=0.0, le=1.0)
    k: Optional[int] = Field(None, ge=1, description="K used in Recall@K and NDCG@K")
    retrieved_ids: List[str] = Field(default_factory=list)
    relevant_ids: List[str] = Field(default_factory=list)


class GenerationScores(BaseModel):
    """Generation metric scores for a single query."""

    faithfulness: Optional[float] = Field(None, ge=0.0, le=1.0)
    answer_relevancy: Optional[float] = Field(None, ge=0.0, le=1.0)
    context_precision: Optional[float] = Field(None, ge=0.0, le=1.0)


class EvaluationResult(BaseModel):
    """Complete evaluation record for one query."""

    query_id: str = Field(..., description="Unique identifier from the test dataset")
    query: str = Field(..., description="The user query text")
    answer: str = Field(default="", description="Generated answer under evaluation")
    ground_truth_answer: Optional[str] = Field(None)

    retrieval: RetrievalScores = Field(default_factory=RetrievalScores)
    generation: GenerationScores = Field(default_factory=GenerationScores)

    status: EvaluationStatus = EvaluationStatus.PASS
    error_message: Optional[str] = None
    latency_ms: Optional[float] = Field(None, ge=0.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def composite_score(self) -> Optional[float]:
        """Mean of all non-None metric values."""
        values = [
            v for v in [
                self.retrieval.recall_at_k,
                self.retrieval.mrr,
                self.retrieval.ndcg,
                self.generation.faithfulness,
                self.generation.answer_relevancy,
                self.generation.context_precision,
            ]
            if v is not None
        ]
        return round(sum(values) / len(values), 4) if values else None


# ---------------------------------------------------------------------------
# Aggregate report
# ---------------------------------------------------------------------------


class AggregateMetrics(BaseModel):
    """Macro-averaged metrics across the full evaluation set."""

    recall_at_k: Optional[float] = None
    mrr: Optional[float] = None
    ndcg: Optional[float] = None
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    composite_score: Optional[float] = None

    # Standard deviations
    recall_at_k_std: Optional[float] = None
    mrr_std: Optional[float] = None
    ndcg_std: Optional[float] = None
    faithfulness_std: Optional[float] = None
    answer_relevancy_std: Optional[float] = None
    context_precision_std: Optional[float] = None


class EvaluationReport(BaseModel):
    """Top-level report returned by the evaluation pipeline."""

    run_id: str
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    pipeline_version: Optional[str] = None
    k: int = Field(5, ge=1)
    total_queries: int = Field(0, ge=0)
    passed: int = Field(0, ge=0)
    failed: int = Field(0, ge=0)
    errors: int = Field(0, ge=0)

    aggregate: AggregateMetrics = Field(default_factory=AggregateMetrics)
    results: List[EvaluationResult] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_counts(self) -> "EvaluationReport":
        self.total_queries = len(self.results)
        self.passed = sum(1 for r in self.results if r.status == EvaluationStatus.PASS)
        self.failed = sum(1 for r in self.results if r.status == EvaluationStatus.FAIL)
        self.errors = sum(1 for r in self.results if r.status == EvaluationStatus.ERROR)
        return self

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total_queries if self.total_queries else 0.0
