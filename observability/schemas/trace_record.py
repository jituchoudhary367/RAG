"""
Trace Record Schema
===================
Canonical data contracts for every object produced and consumed by the
observability layer.  All tracers, monitors, and exporters share these
types so components are freely composable.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ------------------------------------------------------------------
# Enums
# ------------------------------------------------------------------

class TraceStatus(str, Enum):
    SUCCESS   = "success"
    FAILURE   = "failure"
    TIMEOUT   = "timeout"
    PARTIAL   = "partial"    # some pipeline stages failed but answer produced


class PipelineStage(str, Enum):
    QUERY_PROCESSING  = "query_processing"
    SPARSE_RETRIEVAL  = "sparse_retrieval"
    DENSE_RETRIEVAL   = "dense_retrieval"
    FUSION            = "fusion"
    RERANKING         = "reranking"
    CHUNKING          = "chunking"
    EMBEDDING         = "embedding"
    LLM_GENERATION    = "llm_generation"
    CITATION          = "citation"
    VALIDATION        = "validation"
    TOTAL             = "total"


class AlertSeverity(str, Enum):
    INFO     = "info"
    WARNING  = "warning"
    CRITICAL = "critical"


# ------------------------------------------------------------------
# Span (single pipeline stage timing)
# ------------------------------------------------------------------

@dataclass
class SpanRecord:
    """
    Timing record for one pipeline stage.

    Fields
    ------
    span_id:    Unique identifier for this span.
    trace_id:   Parent trace this span belongs to.
    stage:      Which pipeline stage.
    start_time: Unix timestamp (seconds).
    end_time:   Unix timestamp (seconds).
    status:     Stage-level success/failure.
    metadata:   Arbitrary stage-specific metadata.
    error:      Exception message if stage failed.
    """
    trace_id: str
    stage: PipelineStage
    start_time: float
    end_time: float
    status: TraceStatus = TraceStatus.SUCCESS
    metadata: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    span_id: str = field(default_factory=lambda: "span_" + uuid.uuid4().hex[:12])

    @property
    def latency_ms(self) -> float:
        return round((self.end_time - self.start_time) * 1000, 2)

    def to_dict(self) -> dict:
        return {
            "span_id":    self.span_id,
            "trace_id":   self.trace_id,
            "stage":      self.stage.value,
            "latency_ms": self.latency_ms,
            "status":     self.status.value,
            "error":      self.error,
            "metadata":   self.metadata,
        }


# ------------------------------------------------------------------
# Token usage
# ------------------------------------------------------------------

@dataclass
class TokenUsage:
    """Token consumption for a single LLM call or pipeline run."""
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embedding_tokens

    def to_dict(self) -> dict:
        return {
            "input_tokens":     self.input_tokens,
            "output_tokens":    self.output_tokens,
            "embedding_tokens": self.embedding_tokens,
            "total_tokens":     self.total_tokens,
            "model":            self.model,
        }


# ------------------------------------------------------------------
# Cost breakdown
# ------------------------------------------------------------------

@dataclass
class CostBreakdown:
    """USD cost for a single pipeline run."""
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    retrieval_cost_usd: float = 0.0    # e.g. Pinecone query cost

    @property
    def total_usd(self) -> float:
        return round(
            self.input_cost_usd
            + self.output_cost_usd
            + self.embedding_cost_usd
            + self.retrieval_cost_usd,
            6,
        )

    def to_dict(self) -> dict:
        return {
            "input_cost_usd":     round(self.input_cost_usd, 6),
            "output_cost_usd":    round(self.output_cost_usd, 6),
            "embedding_cost_usd": round(self.embedding_cost_usd, 6),
            "retrieval_cost_usd": round(self.retrieval_cost_usd, 6),
            "total_usd":          self.total_usd,
        }


# ------------------------------------------------------------------
# Retrieval quality signals
# ------------------------------------------------------------------

@dataclass
class RetrievalMetrics:
    """Quality signals from the retrieval stage."""
    retrieved_chunks: int = 0
    bm25_results: int = 0
    vector_results: int = 0
    fusion_results: int = 0
    top_bm25_score: float = 0.0
    top_vector_score: float = 0.0
    top_final_score: float = 0.0
    # Optional evaluation metrics (require ground truth)
    recall_at_k: Optional[float] = None
    precision_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "retrieved_chunks":  self.retrieved_chunks,
            "bm25_results":      self.bm25_results,
            "vector_results":    self.vector_results,
            "fusion_results":    self.fusion_results,
            "top_bm25_score":    round(self.top_bm25_score, 4),
            "top_vector_score":  round(self.top_vector_score, 4),
            "top_final_score":   round(self.top_final_score, 4),
            "recall_at_k":       self.recall_at_k,
            "precision_at_k":    self.precision_at_k,
            "ndcg_at_k":         self.ndcg_at_k,
        }


# ------------------------------------------------------------------
# Hallucination signals
# ------------------------------------------------------------------

@dataclass
class HallucinationMetrics:
    """Grounding quality signals from the citation / validation stage."""
    hallucination_score: float = 0.0       # 0 = fully grounded, 1 = hallucinated
    grounding_score: float = 1.0           # 1 - hallucination_score
    cited_claims: int = 0
    uncited_claims: int = 0
    verified_citations: int = 0
    partial_citations: int = 0
    conflicting_citations: int = 0
    faithfulness_score: Optional[float] = None   # Ragas / DeepEval

    @property
    def citation_coverage(self) -> float:
        total = self.cited_claims + self.uncited_claims
        return self.cited_claims / total if total else 0.0

    def to_dict(self) -> dict:
        return {
            "hallucination_score":    round(self.hallucination_score, 4),
            "grounding_score":        round(self.grounding_score, 4),
            "citation_coverage":      round(self.citation_coverage, 4),
            "cited_claims":           self.cited_claims,
            "uncited_claims":         self.uncited_claims,
            "verified_citations":     self.verified_citations,
            "partial_citations":      self.partial_citations,
            "conflicting_citations":  self.conflicting_citations,
            "faithfulness_score":     self.faithfulness_score,
        }


# ------------------------------------------------------------------
# Full trace record
# ------------------------------------------------------------------

@dataclass
class TraceRecord:
    """
    Complete observability record for a single end-to-end RAG pipeline run.

    This is the primary artifact written to Langfuse / Phoenix / LangSmith
    and emitted as an OpenTelemetry span.
    """
    query: str
    status: TraceStatus
    latency_ms: float
    trace_id: str = field(default_factory=lambda: "trace_" + uuid.uuid4().hex[:16])
    session_id: str = ""
    user_id: str = ""
    # Sub-stage spans
    spans: list[SpanRecord] = field(default_factory=list)
    # Payload quality
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    hallucination: HallucinationMetrics = field(default_factory=HallucinationMetrics)
    # Answer
    answer_length_chars: int = 0
    answer_length_tokens: int = 0
    # Error
    error: Optional[str] = None
    error_stage: Optional[str] = None
    # Timestamps
    created_at: float = field(default_factory=time.time)
    # Arbitrary tags for filtering in dashboards
    tags: dict[str, str] = field(default_factory=dict)
    # Raw LLM model used
    llm_model: str = ""
    embedding_model: str = ""

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "trace_id":            self.trace_id,
            "session_id":          self.session_id,
            "user_id":             self.user_id,
            "query":               self.query,
            "status":              self.status.value,
            "latency_ms":          round(self.latency_ms, 2),
            "llm_model":           self.llm_model,
            "embedding_model":     self.embedding_model,
            "answer_length_chars": self.answer_length_chars,
            "answer_length_tokens": self.answer_length_tokens,
            "error":               self.error,
            "error_stage":         self.error_stage,
            "created_at":          self.created_at,
            "tags":                self.tags,
            "token_usage":         self.token_usage.to_dict(),
            "cost":                self.cost.to_dict(),
            "retrieval":           self.retrieval.to_dict(),
            "hallucination":       self.hallucination.to_dict(),
            "spans":               [s.to_dict() for s in self.spans],
        }

    # Convenience accessors matching the canonical trace schema in the brief
    @property
    def retrieved_chunks(self) -> int:
        return self.retrieval.retrieved_chunks

    @property
    def tokens_input(self) -> int:
        return self.token_usage.input_tokens

    @property
    def tokens_output(self) -> int:
        return self.token_usage.output_tokens

    @property
    def cost_usd(self) -> float:
        return self.cost.total_usd

    @property
    def hallucination_score(self) -> float:
        return self.hallucination.hallucination_score


# ------------------------------------------------------------------
# Alert record
# ------------------------------------------------------------------

@dataclass
class AlertRecord:
    """Fired when a monitored metric crosses a threshold."""
    alert_id: str = field(default_factory=lambda: "alert_" + uuid.uuid4().hex[:10])
    trace_id: str = ""
    severity: AlertSeverity = AlertSeverity.WARNING
    metric_name: str = ""
    metric_value: float = 0.0
    threshold: float = 0.0
    message: str = ""
    fired_at: float = field(default_factory=time.time)
    resolved: bool = False

    def to_dict(self) -> dict:
        return {
            "alert_id":     self.alert_id,
            "trace_id":     self.trace_id,
            "severity":     self.severity.value,
            "metric_name":  self.metric_name,
            "metric_value": self.metric_value,
            "threshold":    self.threshold,
            "message":      self.message,
            "fired_at":     self.fired_at,
            "resolved":     self.resolved,
        }
