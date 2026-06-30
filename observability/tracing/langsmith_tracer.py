"""
LangSmith Tracer
================
Sends RAG pipeline traces to LangSmith for dataset creation, evaluation
runs, and prompt management.

Features
--------
  • Run hierarchy: chain → retriever → llm (matches LangSmith's native UI)
  • Automatic dataset logging (each query+answer pair can be added to a dataset)
  • Evaluation feedback submission (scores keyed by metric name)
  • Tag-based filtering and project routing
  • Thread-safe; uses LangSmith's own async buffering
  • No-op when langsmith is not installed or API key is missing
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from langsmith import Client as LangSmithClient
    from langsmith.run_helpers import traceable
    _LANGSMITH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LANGSMITH_AVAILABLE = False
    logger.info("langsmith not installed – LangSmithTracer will be a no-op.")

from observability.schemas.trace_record import (
    PipelineStage,
    TraceRecord,
    TraceStatus,
)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class LangSmithConfig:
    api_key_env: str = "LANGCHAIN_API_KEY"
    endpoint_env: str = "LANGCHAIN_ENDPOINT"
    project_env: str = "LANGCHAIN_PROJECT"
    default_endpoint: str = "https://api.smith.langchain.com"
    default_project: str = "rag-pipeline"
    # Dataset creation
    auto_add_to_dataset: bool = False
    dataset_name: str = "rag-traces"
    # Feedback metric names
    feedback_hallucination: str = "hallucination_score"
    feedback_faithfulness: str = "faithfulness"
    feedback_latency: str = "latency_ms"
    feedback_retrieval: str = "retrieval_score"


# ------------------------------------------------------------------
# Client singleton
# ------------------------------------------------------------------

_CLIENT: Optional[Any] = None


def _get_client(cfg: LangSmithConfig) -> Optional[Any]:
    global _CLIENT
    if not _LANGSMITH_AVAILABLE:
        return None
    if _CLIENT is not None:
        return _CLIENT

    api_key  = os.environ.get(cfg.api_key_env, "")
    endpoint = os.environ.get(cfg.endpoint_env, cfg.default_endpoint)
    if not api_key:
        logger.warning(
            "LangSmith API key not set (%s). Tracing disabled.", cfg.api_key_env
        )
        return None

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    _CLIENT = LangSmithClient(api_url=endpoint, api_key=api_key)
    logger.info("LangSmith client initialised (endpoint=%s).", endpoint)
    return _CLIENT


# ------------------------------------------------------------------
# Run type helpers
# ------------------------------------------------------------------

def _run_type(stage: PipelineStage) -> str:
    if stage == PipelineStage.LLM_GENERATION:
        return "llm"
    if stage in (PipelineStage.SPARSE_RETRIEVAL, PipelineStage.DENSE_RETRIEVAL,
                 PipelineStage.FUSION, PipelineStage.RERANKING):
        return "retriever"
    if stage == PipelineStage.EMBEDDING:
        return "embedding"
    return "chain"


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class LangSmithTracer:
    """
    Emit RAG pipeline trace records to LangSmith.

    Usage
    -----
    ::

        tracer = LangSmithTracer()
        tracer.trace(record)
    """

    def __init__(self, config: Optional[LangSmithConfig] = None) -> None:
        self.cfg = config or LangSmithConfig()
        self._client = _get_client(self.cfg)
        self._project = os.environ.get(
            self.cfg.project_env, self.cfg.default_project
        )

    # ------------------------------------------------------------------
    def trace(self, record: TraceRecord) -> Optional[str]:
        """
        Post a TraceRecord to LangSmith as a nested run hierarchy.

        Returns the root run ID, or None when tracing is disabled.
        """
        if not self._client:
            return None
        try:
            return self._emit(record)
        except Exception as exc:
            logger.error("LangSmithTracer.trace failed: %s", exc, exc_info=True)
            return None

    def submit_feedback(
        self,
        run_id: str,
        metric: str,
        score: float,
        comment: str = "",
    ) -> None:
        """Submit an evaluation score for an existing run."""
        if not self._client:
            return
        try:
            self._client.create_feedback(
                run_id=run_id,
                key=metric,
                score=score,
                comment=comment or None,
            )
        except Exception as exc:
            logger.warning("LangSmith feedback submission failed: %s", exc)

    # ------------------------------------------------------------------
    def _emit(self, record: TraceRecord) -> str:
        client  = self._client
        cfg     = self.cfg
        root_id = str(uuid.UUID(record.trace_id.replace("trace_", "").ljust(32, "0")[:32]))

        # ── Root chain run ───────────────────────────────────────────
        client.create_run(
            id=root_id,
            name="rag_pipeline",
            run_type="chain",
            project_name=self._project,
            inputs={"query": record.query},
            outputs={"status": record.status.value},
            extra={
                "llm_model":       record.llm_model,
                "embedding_model": record.embedding_model,
                "latency_ms":      record.latency_ms,
                "cost_usd":        record.cost_usd,
                "tags":            record.tags,
            },
            error=record.error,
            tags=list(record.tags.values()),
        )

        # ── Child runs per span ──────────────────────────────────────
        child_ids: dict[str, str] = {}
        for span in record.spans:
            child_id = str(uuid.uuid4())
            child_ids[span.span_id] = child_id
            try:
                client.create_run(
                    id=child_id,
                    name=span.stage.value,
                    run_type=_run_type(span.stage),
                    parent_run_id=root_id,
                    project_name=self._project,
                    inputs={"stage": span.stage.value},
                    outputs={"latency_ms": span.latency_ms},
                    extra=span.metadata,
                    error=span.error,
                )
                # Patch end time
                client.update_run(
                    run_id=child_id,
                    end_time=_unix_to_datetime(span.end_time),
                )
            except Exception as exc:
                logger.debug("Failed to emit span '%s': %s", span.span_id, exc)

        # ── Close root run ───────────────────────────────────────────
        client.update_run(
            run_id=root_id,
            end_time=_unix_to_datetime(record.created_at + record.latency_ms / 1000),
        )

        # ── Feedback scores ─────────────────────────────────────────
        self._submit_scores(root_id, record)

        # ── Dataset logging ─────────────────────────────────────────
        if cfg.auto_add_to_dataset and record.status == TraceStatus.SUCCESS:
            self._add_to_dataset(record)

        return root_id

    def _submit_scores(self, run_id: str, record: TraceRecord) -> None:
        cfg = self.cfg
        scores = [
            (cfg.feedback_hallucination, record.hallucination.hallucination_score),
            (cfg.feedback_retrieval,     record.retrieval.top_final_score),
            (cfg.feedback_latency,       record.latency_ms),
        ]
        if record.hallucination.faithfulness_score is not None:
            scores.append((cfg.feedback_faithfulness, record.hallucination.faithfulness_score))

        for key, value in scores:
            self.submit_feedback(run_id, key, float(value))

    def _add_to_dataset(self, record: TraceRecord) -> None:
        try:
            datasets = {d.name for d in self._client.list_datasets()}
            if self.cfg.dataset_name not in datasets:
                self._client.create_dataset(self.cfg.dataset_name)
            self._client.create_example(
                inputs={"query": record.query},
                outputs={"status": record.status.value},
                dataset_name=self.cfg.dataset_name,
            )
        except Exception as exc:
            logger.debug("Dataset logging failed: %s", exc)


# ------------------------------------------------------------------
import datetime as _dt

def _unix_to_datetime(unix: float) -> _dt.datetime:
    return _dt.datetime.utcfromtimestamp(unix)
