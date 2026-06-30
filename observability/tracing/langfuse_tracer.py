"""
Langfuse Tracer
===============
Sends :class:`~observability.schemas.trace_record.TraceRecord` objects to
Langfuse for LLM observability, cost tracking, and quality evaluation.

Features
--------
  • Trace + generation + span hierarchy that mirrors Langfuse's data model
  • Async flush with configurable batch size
  • Score submission (hallucination, faithfulness, retrieval quality)
  • Session and user-level grouping
  • Thread-safe singleton client management
  • Graceful degradation when langfuse is not installed
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from langfuse import Langfuse
    from langfuse.model import CreateTrace, CreateGeneration, CreateSpan, CreateScore
    _LANGFUSE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LANGFUSE_AVAILABLE = False
    logger.info("langfuse not installed – LangfuseTracer will be a no-op.")

from observability.schemas.trace_record import (
    PipelineStage,
    SpanRecord,
    TraceRecord,
    TraceStatus,
)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class LangfuseConfig:
    public_key_env: str = "LANGFUSE_PUBLIC_KEY"
    secret_key_env: str = "LANGFUSE_SECRET_KEY"
    host_env: str = "LANGFUSE_HOST"
    default_host: str = "https://cloud.langfuse.com"
    flush_at: int = 15          # flush after N events
    flush_interval: float = 5.0 # flush after N seconds
    debug: bool = False
    # Score names for standard RAG metrics
    score_hallucination: str = "hallucination_score"
    score_faithfulness: str = "faithfulness_score"
    score_retrieval: str = "retrieval_top_score"
    score_latency: str = "latency_ms"


# ------------------------------------------------------------------
# Singleton client
# ------------------------------------------------------------------

_CLIENT_LOCK = threading.Lock()
_CLIENT: Optional[Any] = None


def _get_client(cfg: LangfuseConfig) -> Optional[Any]:
    global _CLIENT
    if not _LANGFUSE_AVAILABLE:
        return None
    with _CLIENT_LOCK:
        if _CLIENT is None:
            public_key = os.environ.get(cfg.public_key_env, "")
            secret_key = os.environ.get(cfg.secret_key_env, "")
            host = os.environ.get(cfg.host_env, cfg.default_host)
            if not public_key or not secret_key:
                logger.warning(
                    "Langfuse keys not set (%s / %s). Tracing disabled.",
                    cfg.public_key_env, cfg.secret_key_env,
                )
                return None
            _CLIENT = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
                flush_at=cfg.flush_at,
                flush_interval=cfg.flush_interval,
                debug=cfg.debug,
            )
            logger.info("Langfuse client initialised (host=%s).", host)
    return _CLIENT


# ------------------------------------------------------------------
# Stage → Langfuse observation type mapping
# ------------------------------------------------------------------

_GENERATION_STAGES = {
    PipelineStage.LLM_GENERATION,
    PipelineStage.EMBEDDING,
}


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class LangfuseTracer:
    """
    Emit RAG pipeline trace records to Langfuse.

    Usage
    -----
    ::

        tracer = LangfuseTracer()
        tracer.trace(record)   # fire-and-forget
        tracer.flush()         # call at shutdown
    """

    def __init__(self, config: Optional[LangfuseConfig] = None) -> None:
        self.cfg = config or LangfuseConfig()
        self._client = _get_client(self.cfg)

    # ------------------------------------------------------------------
    def trace(self, record: TraceRecord) -> Optional[str]:
        """
        Send a complete TraceRecord to Langfuse.

        Returns the Langfuse trace ID, or None when tracing is disabled.
        """
        if not self._client:
            return None

        try:
            return self._emit(record)
        except Exception as exc:
            logger.error("LangfuseTracer.trace failed: %s", exc, exc_info=True)
            return None

    def flush(self) -> None:
        """Flush the Langfuse client's internal queue."""
        if self._client:
            try:
                self._client.flush()
            except Exception as exc:
                logger.warning("Langfuse flush failed: %s", exc)

    def shutdown(self) -> None:
        """Flush and shutdown."""
        if self._client:
            try:
                self._client.shutdown()
            except Exception as exc:
                logger.warning("Langfuse shutdown failed: %s", exc)

    # ------------------------------------------------------------------
    def _emit(self, record: TraceRecord) -> str:
        client = self._client
        cfg = self.cfg

        # ── Top-level trace ───────────────────────────────────────────
        trace = client.trace(
            id=record.trace_id,
            name="rag_pipeline",
            input={"query": record.query},
            output={"status": record.status.value},
            user_id=record.user_id or None,
            session_id=record.session_id or None,
            metadata={
                "llm_model":       record.llm_model,
                "embedding_model": record.embedding_model,
                "latency_ms":      record.latency_ms,
                "cost_usd":        record.cost_usd,
                **record.tags,
            },
            tags=list(record.tags.values()),
        )

        # ── Sub-spans ────────────────────────────────────────────────
        for span in record.spans:
            self._emit_span(trace, span, record)

        # ── Scores ──────────────────────────────────────────────────
        self._emit_scores(client, record)

        return record.trace_id

    def _emit_span(self, trace: Any, span: SpanRecord, record: TraceRecord) -> None:
        is_generation = span.stage in _GENERATION_STAGES
        common = dict(
            trace_id=record.trace_id,
            name=span.stage.value,
            start_time=_ts(span.start_time),
            end_time=_ts(span.end_time),
            metadata=span.metadata,
            level="ERROR" if span.status == TraceStatus.FAILURE else "DEFAULT",
        )
        if is_generation:
            usage = record.token_usage if span.stage == PipelineStage.LLM_GENERATION else None
            trace.generation(
                **common,
                model=record.llm_model or "unknown",
                usage={
                    "input":  usage.input_tokens  if usage else 0,
                    "output": usage.output_tokens if usage else 0,
                    "total":  usage.total_tokens  if usage else 0,
                } if usage else None,
            )
        else:
            trace.span(**common)

    def _emit_scores(self, client: Any, record: TraceRecord) -> None:
        cfg = self.cfg
        scores = [
            (cfg.score_hallucination, record.hallucination.hallucination_score),
            (cfg.score_retrieval,     record.retrieval.top_final_score),
            (cfg.score_latency,       record.latency_ms),
        ]
        if record.hallucination.faithfulness_score is not None:
            scores.append((cfg.score_faithfulness, record.hallucination.faithfulness_score))

        for name, value in scores:
            try:
                client.score(
                    trace_id=record.trace_id,
                    name=name,
                    value=float(value),
                )
            except Exception as exc:
                logger.debug("Score submission failed (%s): %s", name, exc)


# ------------------------------------------------------------------
import datetime as _dt

def _ts(unix: float) -> _dt.datetime:
    return _dt.datetime.utcfromtimestamp(unix)
