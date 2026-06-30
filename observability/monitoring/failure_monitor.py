"""
Failure Monitor
===============
Tracks pipeline failures by stage, computes rolling error rates, and fires
alerts when failure rates exceed thresholds.  Maintains a structured failure
log for root-cause analysis.
"""
from __future__ import annotations
import logging, threading, time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)
from observability.schemas.trace_record import AlertRecord, AlertSeverity, TraceRecord, TraceStatus

@dataclass
class FailureMonitorConfig:
    window_seconds: int = 3600
    warning_failure_rate: float = 0.05    # 5%
    critical_failure_rate: float = 0.15   # 15%
    min_samples: int = 20                 # minimum before rate alerts fire

@dataclass
class _FailureEntry:
    trace_id: str
    stage: str
    error: str
    timestamp: float

class FailureMonitor:
    """
    Track and alert on RAG pipeline failure rates.

    Usage
    -----
    ::

        monitor = FailureMonitor()
        alerts  = monitor.record(trace_record)
        summary = monitor.summary()
    """
    def __init__(self, config: Optional[FailureMonitorConfig] = None) -> None:
        self.cfg = config or FailureMonitorConfig()
        # Rolling window: (timestamp, is_failure)
        self._window: deque[tuple[float, bool]] = deque()
        # Stage-level error counts
        self._stage_errors: dict[str, int] = defaultdict(int)
        self._stage_total: dict[str, int] = defaultdict(int)
        # Failure log
        self._failure_log: deque[_FailureEntry] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._alerts: deque[AlertRecord] = deque(maxlen=100)

    def record(self, record: TraceRecord) -> list[AlertRecord]:
        is_failure = record.status in (TraceStatus.FAILURE, TraceStatus.TIMEOUT)
        now = time.time()
        with self._lock:
            self._window.append((now, is_failure))
            cutoff = now - self.cfg.window_seconds
            while self._window and self._window[0][0] < cutoff:
                self._window.popleft()
            # Stage-level tracking
            for span in record.spans:
                self._stage_total[span.stage.value] += 1
                if span.status == TraceStatus.FAILURE:
                    self._stage_errors[span.stage.value] += 1
            if is_failure and record.error:
                self._failure_log.append(_FailureEntry(
                    trace_id=record.trace_id,
                    stage=record.error_stage or "unknown",
                    error=record.error[:300],
                    timestamp=now,
                ))
        alerts = self._check_failure_rate(record.trace_id)
        for a in alerts:
            self._alerts.append(a)
        return alerts

    def summary(self) -> dict:
        with self._lock:
            total   = len(self._window)
            failed  = sum(1 for _, f in self._window if f)
            rate    = failed / max(total, 1)
            stage_rates = {
                s: {
                    "errors": self._stage_errors[s],
                    "total":  self._stage_total[s],
                    "rate":   round(self._stage_errors[s] / max(self._stage_total[s], 1), 4),
                }
                for s in self._stage_total
            }
        return {
            "window_requests":   total,
            "window_failures":   failed,
            "failure_rate":      round(rate, 4),
            "failure_rate_pct":  round(rate * 100, 2),
            "stage_rates":       stage_rates,
            "recent_errors":     [
                {"trace_id": e.trace_id, "stage": e.stage, "error": e.error}
                for e in list(self._failure_log)[-5:]
            ],
        }

    def recent_alerts(self, n: int = 10) -> list[dict]:
        return [a.to_dict() for a in list(self._alerts)[-n:]]

    def _check_failure_rate(self, trace_id: str) -> list[AlertRecord]:
        with self._lock:
            total  = len(self._window)
            failed = sum(1 for _, f in self._window if f)
        if total < self.cfg.min_samples:
            return []
        rate = failed / total
        if rate >= self.cfg.critical_failure_rate:
            return [AlertRecord(
                trace_id=trace_id, severity=AlertSeverity.CRITICAL,
                metric_name="failure_rate",
                metric_value=round(rate * 100, 2),
                threshold=self.cfg.critical_failure_rate * 100,
                message=f"Failure rate {rate*100:.1f}% exceeds critical threshold {self.cfg.critical_failure_rate*100:.1f}%.",
            )]
        if rate >= self.cfg.warning_failure_rate:
            return [AlertRecord(
                trace_id=trace_id, severity=AlertSeverity.WARNING,
                metric_name="failure_rate",
                metric_value=round(rate * 100, 2),
                threshold=self.cfg.warning_failure_rate * 100,
                message=f"Failure rate {rate*100:.1f}% exceeds warning threshold.",
            )]
        return []
