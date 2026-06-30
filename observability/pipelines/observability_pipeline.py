"""
Observability Pipeline
======================
Orchestrates all observability components into a single injectable object
that the RAG pipeline calls at the start, end, and on error of each run.

Architecture
------------
The pipeline is designed to be a zero-friction wrapper:

  1. Call ``pipeline.start(query, session_id)`` → returns a TraceContext.
  2. Use the TraceContext as a context manager or manually call stage methods.
  3. Call ``pipeline.finish(ctx, answer, chunks)`` → emits all metrics/traces.

All I/O to tracing backends is non-blocking (ThreadPool fan-out inside
TraceExporter) so the critical path is not slowed.

Usage
-----
::

    obs = ObservabilityPipeline.from_config(ObservabilityConfig(
        langfuse_enabled=True,
        phoenix_enabled=True,
        prometheus_enabled=True,
    ))

    ctx = obs.start(query="What is the leave policy?", session_id="sess-123")
    ctx.start_stage(PipelineStage.DENSE_RETRIEVAL)
    # ... do retrieval ...
    ctx.end_stage(PipelineStage.DENSE_RETRIEVAL, metadata={"chunks": 10})
    result = obs.finish(ctx, answer=answer, contexts=chunk_texts)
    print(result.trace_id, result.hallucination_score)
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

from observability.dashboards.analytics_report import AnalyticsReport
from observability.hallucination.grounding_checker import GroundingChecker
from observability.hallucination.hallucination_detector import (
    HallucinationDetector,
    HallucinationDetectorConfig,
)
from observability.monitoring.cost_monitor import CostMonitor
from observability.monitoring.failure_monitor import FailureMonitor
from observability.monitoring.latency_monitor import LatencyMonitor
from observability.monitoring.token_monitor import TokenMonitor
from observability.schemas.trace_record import (
    AlertRecord,
    CostBreakdown,
    HallucinationMetrics,
    PipelineStage,
    RetrievalMetrics,
    SpanRecord,
    TokenUsage,
    TraceRecord,
    TraceStatus,
)
from observability.telemetry.metrics_collector import MetricsCollector
from observability.telemetry.trace_exporter import TraceExporter
from observability.tracing.langfuse_tracer import LangfuseTracer
from observability.tracing.langsmith_tracer import LangSmithTracer
from observability.tracing.phoenix_tracer import PhoenixTracer


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class ObservabilityConfig:
    # Enable flags
    langfuse_enabled: bool = True
    phoenix_enabled: bool = False
    langsmith_enabled: bool = False
    prometheus_enabled: bool = True
    # Hallucination
    hallucination_enabled: bool = True
    hallucination_config: HallucinationDetectorConfig = field(
        default_factory=HallucinationDetectorConfig
    )
    # Grounding
    grounding_enabled: bool = True
    # Service metadata
    service_name: str = "rag-pipeline"
    environment: str = "production"
    # Embedder for hallucination (optional)
    embedder: Optional[Any] = None


# ------------------------------------------------------------------
# Trace context (per-request mutable state)
# ------------------------------------------------------------------

class TraceContext:
    """
    Mutable per-request context that accumulates span timings.

    Created by :meth:`ObservabilityPipeline.start` and consumed by
    :meth:`ObservabilityPipeline.finish`.
    """

    def __init__(
        self,
        query: str,
        session_id: str = "",
        user_id: str = "",
        tags: Optional[dict[str, str]] = None,
    ) -> None:
        self.trace_id   = "trace_" + uuid.uuid4().hex[:16]
        self.query      = query
        self.session_id = session_id
        self.user_id    = user_id
        self.tags       = tags or {}
        self._start_time = time.perf_counter()
        self._wall_start = time.time()
        self._spans: list[SpanRecord] = []
        self._active_stages: dict[PipelineStage, float] = {}
        self.token_usage   = TokenUsage()
        self.cost          = CostBreakdown()
        self.retrieval     = RetrievalMetrics()
        self.hallucination = HallucinationMetrics()
        self.llm_model     = ""
        self.embedding_model = ""
        self.error: Optional[str]        = None
        self.error_stage: Optional[str]  = None

    # ------------------------------------------------------------------
    def start_stage(self, stage: PipelineStage) -> None:
        self._active_stages[stage] = time.perf_counter()

    def end_stage(
        self,
        stage: PipelineStage,
        status: TraceStatus = TraceStatus.SUCCESS,
        metadata: Optional[dict] = None,
        error: Optional[str] = None,
    ) -> SpanRecord:
        start_pc = self._active_stages.pop(stage, time.perf_counter())
        end_pc   = time.perf_counter()
        elapsed  = (end_pc - start_pc)
        span = SpanRecord(
            trace_id=self.trace_id,
            stage=stage,
            start_time=self._wall_start + (start_pc - self._start_time),
            end_time=self._wall_start + (end_pc - self._start_time),
            status=status,
            metadata=metadata or {},
            error=error,
        )
        self._spans.append(span)
        return span

    @contextmanager
    def stage(
        self,
        pipeline_stage: PipelineStage,
        metadata: Optional[dict] = None,
    ) -> Generator[None, None, None]:
        """Context manager for timing a pipeline stage."""
        self.start_stage(pipeline_stage)
        try:
            yield
            self.end_stage(pipeline_stage, TraceStatus.SUCCESS, metadata)
        except Exception as exc:
            self.end_stage(pipeline_stage, TraceStatus.FAILURE, metadata, error=str(exc))
            raise

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start_time) * 1000


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

class ObservabilityPipeline:
    """
    Single injectable observability object for the RAG pipeline.

    Usage
    -----
    ::

        obs = ObservabilityPipeline.from_config(config)
        ctx = obs.start(query)
        with ctx.stage(PipelineStage.DENSE_RETRIEVAL):
            results = retriever.search(query_vector)
        record = obs.finish(ctx, answer=answer, contexts=contexts)
    """

    def __init__(
        self,
        exporter: TraceExporter,
        metrics: MetricsCollector,
        latency_monitor: LatencyMonitor,
        token_monitor: TokenMonitor,
        cost_monitor: CostMonitor,
        failure_monitor: FailureMonitor,
        hallucination_detector: Optional[HallucinationDetector],
        grounding_checker: Optional[GroundingChecker],
        analytics: AnalyticsReport,
        config: ObservabilityConfig,
    ) -> None:
        self._exporter          = exporter
        self._metrics           = metrics
        self._latency_monitor   = latency_monitor
        self._token_monitor     = token_monitor
        self._cost_monitor      = cost_monitor
        self._failure_monitor   = failure_monitor
        self._hallucination     = hallucination_detector
        self._grounding         = grounding_checker
        self._analytics         = analytics
        self.cfg                = config

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: ObservabilityConfig) -> "ObservabilityPipeline":
        """Build a fully-wired pipeline from a config object."""
        exporter = TraceExporter()

        if config.langfuse_enabled:
            tracer = LangfuseTracer()
            exporter.register("langfuse", tracer.trace)

        if config.phoenix_enabled:
            tracer = PhoenixTracer()
            exporter.register("phoenix", tracer.trace)

        if config.langsmith_enabled:
            tracer = LangSmithTracer()
            exporter.register("langsmith", tracer.trace)

        metrics = MetricsCollector()

        hallucination_detector = (
            HallucinationDetector(config.hallucination_config)
            if config.hallucination_enabled else None
        )
        grounding_checker = (
            GroundingChecker(embedder=config.embedder)
            if config.grounding_enabled else None
        )

        return cls(
            exporter=exporter,
            metrics=metrics,
            latency_monitor=LatencyMonitor(),
            token_monitor=TokenMonitor(),
            cost_monitor=CostMonitor(),
            failure_monitor=FailureMonitor(),
            hallucination_detector=hallucination_detector,
            grounding_checker=grounding_checker,
            analytics=AnalyticsReport(),
            config=config,
        )

    # ------------------------------------------------------------------
    def start(
        self,
        query: str,
        session_id: str = "",
        user_id: str = "",
        tags: Optional[dict[str, str]] = None,
    ) -> TraceContext:
        """Create a new TraceContext for an incoming request."""
        ctx = TraceContext(
            query=query,
            session_id=session_id,
            user_id=user_id,
            tags={
                "environment": self.cfg.environment,
                "service":     self.cfg.service_name,
                **(tags or {}),
            },
        )
        self._metrics.increment_active()
        return ctx

    # ------------------------------------------------------------------
    def finish(
        self,
        ctx: TraceContext,
        answer: str = "",
        contexts: Optional[list[str]] = None,
        status: Optional[TraceStatus] = None,
    ) -> TraceRecord:
        """
        Finalise a request: compute metrics, run hallucination detection,
        emit to all backends.

        Returns the completed :class:`TraceRecord`.
        """
        self._metrics.decrement_active()
        contexts = contexts or []

        # ── Determine status ─────────────────────────────────────────
        final_status = status or (
            TraceStatus.FAILURE if ctx.error else TraceStatus.SUCCESS
        )

        # ── Hallucination detection ──────────────────────────────────
        if self._hallucination and answer and contexts:
            try:
                ctx.hallucination = self._hallucination.detect(
                    answer=answer,
                    question=ctx.query,
                    contexts=contexts,
                )
            except Exception as exc:
                logger.warning("Hallucination detection failed: %s", exc)

        # ── Build TraceRecord ────────────────────────────────────────
        record = TraceRecord(
            trace_id=ctx.trace_id,
            query=ctx.query,
            status=final_status,
            latency_ms=ctx.elapsed_ms,
            session_id=ctx.session_id,
            user_id=ctx.user_id,
            spans=ctx._spans,
            token_usage=ctx.token_usage,
            cost=ctx.cost,
            retrieval=ctx.retrieval,
            hallucination=ctx.hallucination,
            answer_length_chars=len(answer),
            answer_length_tokens=len(answer.split()),
            error=ctx.error,
            error_stage=ctx.error_stage,
            tags=ctx.tags,
            llm_model=ctx.llm_model,
            embedding_model=ctx.embedding_model,
            created_at=ctx._wall_start,
        )

        # ── Monitor updates ──────────────────────────────────────────
        alerts: list[AlertRecord] = []
        alerts.extend(self._latency_monitor.record(record))
        alerts.extend(self._token_monitor.record(record))
        alerts.extend(self._cost_monitor.record(record))
        alerts.extend(self._failure_monitor.record(record))
        self._metrics.record(record)
        self._analytics.add(record)

        if alerts:
            logger.warning(
                "[Observability] %d alert(s) fired for trace '%s': %s",
                len(alerts), ctx.trace_id,
                [a.message for a in alerts[:3]],
            )

        # ── Export to tracing backends ───────────────────────────────
        self._exporter.export(record)

        logger.info(
            "[Obs] trace=%s status=%s latency=%.0fms cost=$%.4f halluc=%.3f",
            ctx.trace_id, record.status.value, record.latency_ms,
            record.cost_usd, record.hallucination_score,
        )
        return record

    # ------------------------------------------------------------------
    def record_error(
        self, ctx: TraceContext, error: str, stage: Optional[str] = None
    ) -> None:
        """Mark the context as failed (can be called mid-pipeline)."""
        ctx.error       = error
        ctx.error_stage = stage

    # ------------------------------------------------------------------
    def dashboard_summary(self) -> dict:
        """Return a real-time summary of all monitors."""
        return {
            "latency":       self._latency_monitor.summary(),
            "tokens":        self._token_monitor.summary(),
            "cost":          self._cost_monitor.summary(),
            "failures":      self._failure_monitor.summary(),
            "metrics":       self._metrics.summary(),
            "exporter_health": self._exporter.health(),
        }

    def shutdown(self) -> None:
        """Flush all backends and shut down cleanly."""
        self._exporter.shutdown()
        logger.info("ObservabilityPipeline shut down.")
