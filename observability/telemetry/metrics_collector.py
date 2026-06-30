"""
Metrics Collector
=================
Registers and updates all Prometheus / OTEL metrics for the RAG pipeline.

Metrics defined
---------------
Counters:
  rag_requests_total                – total pipeline invocations by status
  rag_tokens_total                  – cumulative token consumption
  rag_cost_usd_total                – cumulative cost
  rag_errors_total                  – errors by stage

Histograms:
  rag_latency_ms                    – end-to-end and per-stage latency
  rag_retrieved_chunks              – chunks retrieved per query
  rag_hallucination_score           – hallucination score distribution
  rag_retrieval_score               – top retrieval score distribution

Gauges:
  rag_active_requests               – in-flight requests
  rag_last_hallucination_score      – most recent score (for alerting)
  rag_cost_per_hour_usd             – rolling 1-hour cost rate

All metrics carry labels: ``model``, ``environment``, ``stage`` where relevant.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import prometheus_client as prom
    _PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PROMETHEUS_AVAILABLE = False

from observability.schemas.trace_record import (
    PipelineStage,
    TraceRecord,
    TraceStatus,
)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class MetricsConfig:
    namespace: str = "rag"
    default_labels: dict[str, str] = field(default_factory=dict)
    cost_window_seconds: int = 3600   # rolling window for cost-per-hour gauge
    enable_prometheus: bool = True


# ------------------------------------------------------------------
# Prometheus metric registry (module-level singletons)
# ------------------------------------------------------------------

_METRICS_LOCK = threading.Lock()
_METRICS: dict[str, Any] = {}


def _get_or_create(factory, name: str, *args, **kwargs) -> Any:
    with _METRICS_LOCK:
        if name not in _METRICS:
            _METRICS[name] = factory(name, *args, **kwargs)
        return _METRICS[name]


def _build_prometheus_metrics(ns: str) -> dict[str, Any]:
    if not _PROMETHEUS_AVAILABLE:
        return {}
    return {
        # Counters
        "requests":    _get_or_create(prom.Counter,   f"{ns}_requests_total",
                       "Total RAG pipeline requests", ["status", "model", "environment"]),
        "tokens":      _get_or_create(prom.Counter,   f"{ns}_tokens_total",
                       "Total tokens consumed",       ["type", "model"]),
        "cost":        _get_or_create(prom.Counter,   f"{ns}_cost_usd_total",
                       "Total cost in USD",           ["model"]),
        "errors":      _get_or_create(prom.Counter,   f"{ns}_errors_total",
                       "Total errors by stage",       ["stage"]),
        # Histograms
        "latency":     _get_or_create(prom.Histogram, f"{ns}_latency_ms",
                       "Pipeline latency in ms",
                       ["stage", "model"],
                       buckets=[50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]),
        "chunks":      _get_or_create(prom.Histogram, f"{ns}_retrieved_chunks",
                       "Chunks retrieved per query",
                       ["model"],
                       buckets=[1, 3, 5, 10, 20, 50]),
        "hallucination": _get_or_create(prom.Histogram, f"{ns}_hallucination_score",
                       "Hallucination score distribution",
                       ["model"],
                       buckets=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]),
        "retrieval_score": _get_or_create(prom.Histogram, f"{ns}_retrieval_score",
                       "Top retrieval score distribution",
                       ["model"],
                       buckets=[0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]),
        # Gauges
        "active":      _get_or_create(prom.Gauge,     f"{ns}_active_requests",
                       "Currently in-flight requests"),
        "last_halluc": _get_or_create(prom.Gauge,     f"{ns}_last_hallucination_score",
                       "Most recent hallucination score"),
        "cost_per_hr": _get_or_create(prom.Gauge,     f"{ns}_cost_per_hour_usd",
                       "Rolling 1-hour cost rate in USD"),
    }


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class MetricsCollector:
    """
    Record RAG pipeline metrics to Prometheus (and optionally OTEL meters).

    Usage
    -----
    ::

        collector = MetricsCollector()
        collector.record(trace_record)      # call after each pipeline run
        collector.increment_active()        # call at pipeline start
        collector.decrement_active()        # call at pipeline end
    """

    def __init__(
        self,
        config: Optional[MetricsConfig] = None,
        otel_meter: Optional[Any] = None,
    ) -> None:
        self.cfg    = config or MetricsConfig()
        self._prom  = _build_prometheus_metrics(self.cfg.namespace) if self.cfg.enable_prometheus else {}
        self._meter = otel_meter
        # Rolling cost window: deque of (timestamp, cost_usd)
        self._cost_window: deque[tuple[float, float]] = deque()
        self._cost_lock = threading.Lock()
        # In-memory aggregates (used when Prometheus is absent)
        self._counters: dict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------
    def record(self, record: TraceRecord) -> None:
        """Update all metrics from a completed TraceRecord."""
        env   = record.tags.get("environment", "production")
        model = record.llm_model or "unknown"
        status = record.status.value

        self._record_request(status, model, env)
        self._record_latency(record, model)
        self._record_tokens(record, model)
        self._record_cost(record, model)
        self._record_retrieval(record, model)
        self._record_hallucination(record, model)

        if record.status == TraceStatus.FAILURE and record.error_stage:
            self._record_error(record.error_stage)

        self._update_cost_gauge()

    # ------------------------------------------------------------------
    def increment_active(self) -> None:
        self._counters["active"] += 1
        g = self._prom.get("active")
        if g:
            g.inc()

    def decrement_active(self) -> None:
        self._counters["active"] = max(0, self._counters["active"] - 1)
        g = self._prom.get("active")
        if g:
            g.dec()

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Return in-memory aggregated counters (always available)."""
        return dict(self._counters)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _record_request(self, status: str, model: str, env: str) -> None:
        key = f"requests.{status}"
        self._counters[key] += 1
        self._counters["requests.total"] += 1
        c = self._prom.get("requests")
        if c:
            c.labels(status=status, model=model, environment=env).inc()

    def _record_latency(self, record: TraceRecord, model: str) -> None:
        self._counters["latency_ms.total"] += record.latency_ms
        self._counters["latency_ms.count"] += 1
        h = self._prom.get("latency")
        if h:
            h.labels(stage="total", model=model).observe(record.latency_ms)
            for span in record.spans:
                h.labels(stage=span.stage.value, model=model).observe(span.latency_ms)

    def _record_tokens(self, record: TraceRecord, model: str) -> None:
        usage = record.token_usage
        self._counters["tokens.input"]  += usage.input_tokens
        self._counters["tokens.output"] += usage.output_tokens
        self._counters["tokens.total"]  += usage.total_tokens
        c = self._prom.get("tokens")
        if c:
            c.labels(type="input",     model=model).inc(usage.input_tokens)
            c.labels(type="output",    model=model).inc(usage.output_tokens)
            c.labels(type="embedding", model=model).inc(usage.embedding_tokens)

    def _record_cost(self, record: TraceRecord, model: str) -> None:
        usd = record.cost_usd
        self._counters["cost_usd.total"] += usd
        c = self._prom.get("cost")
        if c:
            c.labels(model=model).inc(usd)
        with self._cost_lock:
            self._cost_window.append((time.time(), usd))

    def _record_retrieval(self, record: TraceRecord, model: str) -> None:
        chunks = record.retrieval.retrieved_chunks
        self._counters["chunks.total"] += chunks
        self._counters["chunks.count"] += 1
        h = self._prom.get("chunks")
        if h:
            h.labels(model=model).observe(chunks)
        h2 = self._prom.get("retrieval_score")
        if h2:
            h2.labels(model=model).observe(record.retrieval.top_final_score)

    def _record_hallucination(self, record: TraceRecord, model: str) -> None:
        score = record.hallucination.hallucination_score
        self._counters["hallucination.total"] += score
        self._counters["hallucination.count"] += 1
        h = self._prom.get("hallucination")
        if h:
            h.labels(model=model).observe(score)
        g = self._prom.get("last_halluc")
        if g:
            g.set(score)

    def _record_error(self, stage: str) -> None:
        self._counters[f"errors.{stage}"] += 1
        self._counters["errors.total"] += 1
        c = self._prom.get("errors")
        if c:
            c.labels(stage=stage).inc()

    def _update_cost_gauge(self) -> None:
        now = time.time()
        window = self.cfg.cost_window_seconds
        with self._cost_lock:
            # Prune old entries
            while self._cost_window and self._cost_window[0][0] < now - window:
                self._cost_window.popleft()
            hourly = sum(c for _, c in self._cost_window)
            # Scale to 1 hour if window != 3600
            if window != 3600:
                hourly = hourly * (3600 / window)
        g = self._prom.get("cost_per_hr")
        if g:
            g.set(hourly)
        self._counters["cost_usd_per_hour"] = round(hourly, 6)
