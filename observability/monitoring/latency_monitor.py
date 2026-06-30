"""
Latency Monitor
===============
Tracks end-to-end and per-stage pipeline latency, computes rolling
percentiles (P50 / P95 / P99), fires alerts on threshold breaches,
and exposes a structured summary for dashboard consumption.

All state is in-memory; use alongside Prometheus / OTEL for persistence.
"""

from __future__ import annotations

import logging
import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

from observability.schemas.trace_record import (
    AlertRecord,
    AlertSeverity,
    PipelineStage,
    SpanRecord,
    TraceRecord,
)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class LatencyMonitorConfig:
    window_size: int = 1000
    warning_p95_ms: float = 2000.0
    critical_p95_ms: float = 5000.0
    warning_avg_ms: float = 1000.0
    critical_avg_ms: float = 3000.0
    stage_thresholds_ms: dict[str, float] = field(default_factory=lambda: {
        PipelineStage.LLM_GENERATION.value:  3000.0,
        PipelineStage.DENSE_RETRIEVAL.value: 500.0,
        PipelineStage.EMBEDDING.value:       200.0,
        PipelineStage.RERANKING.value:       300.0,
    })


# ------------------------------------------------------------------
# Rolling percentile helper
# ------------------------------------------------------------------

def _percentile(sorted_data: list[float], p: float) -> float:
    if not sorted_data:
        return 0.0
    n = len(sorted_data)
    idx = (p / 100) * (n - 1)
    lower, upper = int(idx), min(int(idx) + 1, n - 1)
    frac = idx - lower
    return sorted_data[lower] + frac * (sorted_data[upper] - sorted_data[lower])


# ------------------------------------------------------------------
# Stage window
# ------------------------------------------------------------------

@dataclass
class _StageWindow:
    name: str
    samples: deque = field(default_factory=lambda: deque(maxlen=500))

    def add(self, ms: float) -> None:
        self.samples.append(ms)

    def stats(self) -> dict:
        data = sorted(self.samples)
        if not data:
            return {"count": 0, "avg_ms": 0.0, "p95_ms": 0.0}
        return {
            "count":  len(data),
            "avg_ms": round(statistics.mean(data), 2),
            "p50_ms": round(_percentile(data, 50), 2),
            "p95_ms": round(_percentile(data, 95), 2),
            "max_ms": round(max(data), 2),
        }


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class LatencyMonitor:
    """
    Track and alert on RAG pipeline latency.

    Usage
    -----
    ::

        monitor = LatencyMonitor()
        alerts  = monitor.record(trace_record)
        summary = monitor.summary()
    """

    def __init__(self, config: Optional[LatencyMonitorConfig] = None) -> None:
        self.cfg = config or LatencyMonitorConfig()
        self._window: deque[float] = deque(maxlen=self.cfg.window_size)
        self._stage_windows: dict[str, _StageWindow] = {}
        self._lock = threading.Lock()
        self._alerts: deque[AlertRecord] = deque(maxlen=100)

    # ------------------------------------------------------------------
    def record(self, record: TraceRecord) -> list[AlertRecord]:
        """Update latency windows from a TraceRecord. Returns any fired alerts."""
        alerts: list[AlertRecord] = []
        with self._lock:
            self._window.append(record.latency_ms)
            for span in record.spans:
                sw = self._stage_windows.setdefault(
                    span.stage.value, _StageWindow(name=span.stage.value)
                )
                sw.add(span.latency_ms)

        alerts.extend(self._check_total_latency(record.trace_id))
        alerts.extend(self._check_stage_latency(record.trace_id, record.spans))
        for a in alerts:
            self._alerts.append(a)
        return alerts

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        with self._lock:
            data = sorted(self._window)
            stage_copy = {k: v for k, v in self._stage_windows.items()}

        total_stats: dict = {}
        if data:
            total_stats = {
                "sample_count": len(data),
                "avg_ms": round(statistics.mean(data), 2),
                "p50_ms": round(_percentile(data, 50), 2),
                "p95_ms": round(_percentile(data, 95), 2),
                "p99_ms": round(_percentile(data, 99), 2),
                "min_ms": round(min(data), 2),
                "max_ms": round(max(data), 2),
            }
        return {
            "total":         total_stats,
            "stages":        {n: sw.stats() for n, sw in stage_copy.items()},
            "recent_alerts": len(self._alerts),
        }

    def recent_alerts(self, n: int = 10) -> list[dict]:
        return [a.to_dict() for a in list(self._alerts)[-n:]]

    # ------------------------------------------------------------------
    def _check_total_latency(self, trace_id: str) -> list[AlertRecord]:
        alerts = []
        with self._lock:
            data = sorted(self._window)
        if len(data) < 10:
            return alerts
        p95 = _percentile(data, 95)
        avg = statistics.mean(data)
        if p95 >= self.cfg.critical_p95_ms:
            alerts.append(AlertRecord(
                trace_id=trace_id, severity=AlertSeverity.CRITICAL,
                metric_name="p95_latency_ms", metric_value=round(p95, 2),
                threshold=self.cfg.critical_p95_ms,
                message=f"P95 latency {p95:.0f}ms exceeds critical threshold {self.cfg.critical_p95_ms:.0f}ms.",
            ))
        elif p95 >= self.cfg.warning_p95_ms:
            alerts.append(AlertRecord(
                trace_id=trace_id, severity=AlertSeverity.WARNING,
                metric_name="p95_latency_ms", metric_value=round(p95, 2),
                threshold=self.cfg.warning_p95_ms,
                message=f"P95 latency {p95:.0f}ms exceeds warning threshold.",
            ))
        if avg >= self.cfg.critical_avg_ms:
            alerts.append(AlertRecord(
                trace_id=trace_id, severity=AlertSeverity.CRITICAL,
                metric_name="avg_latency_ms", metric_value=round(avg, 2),
                threshold=self.cfg.critical_avg_ms,
                message=f"Average latency {avg:.0f}ms exceeds critical threshold.",
            ))
        return alerts

    def _check_stage_latency(self, trace_id: str, spans: list[SpanRecord]) -> list[AlertRecord]:
        alerts = []
        for span in spans:
            thresh = self.cfg.stage_thresholds_ms.get(span.stage.value)
            if thresh and span.latency_ms >= thresh:
                alerts.append(AlertRecord(
                    trace_id=trace_id, severity=AlertSeverity.WARNING,
                    metric_name=f"stage_latency_ms.{span.stage.value}",
                    metric_value=round(span.latency_ms, 2), threshold=thresh,
                    message=f"Stage '{span.stage.value}' latency {span.latency_ms:.0f}ms exceeds {thresh:.0f}ms.",
                ))
        return alerts
