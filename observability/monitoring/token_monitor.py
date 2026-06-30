"""
Token Monitor
=============
Tracks LLM and embedding token consumption with rolling rate computation,
per-model breakdowns, and budget alerting.
"""
from __future__ import annotations
import logging, threading, time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)
from observability.schemas.trace_record import AlertRecord, AlertSeverity, TraceRecord

@dataclass
class TokenMonitorConfig:
    window_seconds: int = 3600
    daily_budget_tokens: int = 10_000_000
    hourly_budget_tokens: int = 500_000
    warn_at_pct: float = 0.80
    critical_at_pct: float = 0.95

@dataclass
class _ModelTokenStats:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    request_count: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embedding_tokens

    def to_dict(self) -> dict:
        return {
            "model": self.model, "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens, "embedding_tokens": self.embedding_tokens,
            "total_tokens": self.total_tokens, "request_count": self.request_count,
            "avg_tokens_per_req": round(self.total_tokens / max(self.request_count, 1), 1),
        }

class TokenMonitor:
    def __init__(self, config: Optional[TokenMonitorConfig] = None) -> None:
        self.cfg = config or TokenMonitorConfig()
        self._model_stats: dict[str, _ModelTokenStats] = defaultdict(lambda: _ModelTokenStats(model="unknown"))
        self._window: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()
        self._alerts: deque[AlertRecord] = deque(maxlen=100)
        self._daily_total: int = 0
        self._day_start: float = self._start_of_day()

    def record(self, record: TraceRecord) -> list[AlertRecord]:
        usage = record.token_usage
        model = record.llm_model or "unknown"
        with self._lock:
            s = self._model_stats[model]
            s.model = model
            s.input_tokens += usage.input_tokens
            s.output_tokens += usage.output_tokens
            s.embedding_tokens += usage.embedding_tokens
            s.request_count += 1
            now = time.time()
            self._window.append((now, usage.total_tokens))
            cutoff = now - self.cfg.window_seconds
            while self._window and self._window[0][0] < cutoff:
                self._window.popleft()
            if now >= self._day_start + 86400:
                self._daily_total = 0
                self._day_start = self._start_of_day()
            self._daily_total += usage.total_tokens
        alerts = self._check_budgets(record.trace_id)
        for a in alerts:
            self._alerts.append(a)
        return alerts

    def summary(self) -> dict:
        with self._lock:
            hourly = sum(t for _, t in self._window)
            daily  = self._daily_total
            models = {k: v.to_dict() for k, v in self._model_stats.items()}
        return {
            "hourly_tokens": hourly, "daily_tokens": daily,
            "hourly_budget_pct": round(hourly / max(self.cfg.hourly_budget_tokens, 1) * 100, 1),
            "daily_budget_pct":  round(daily / max(self.cfg.daily_budget_tokens, 1) * 100, 1),
            "per_model": models,
        }

    def recent_alerts(self, n: int = 10) -> list[dict]:
        return [a.to_dict() for a in list(self._alerts)[-n:]]

    def _check_budgets(self, trace_id: str) -> list[AlertRecord]:
        alerts = []
        with self._lock:
            hourly = sum(t for _, t in self._window)
            daily  = self._daily_total
        for label, used, budget in [
            ("hourly", hourly, self.cfg.hourly_budget_tokens),
            ("daily",  daily,  self.cfg.daily_budget_tokens),
        ]:
            pct = used / max(budget, 1)
            if pct >= self.cfg.critical_at_pct:
                alerts.append(AlertRecord(
                    trace_id=trace_id, severity=AlertSeverity.CRITICAL,
                    metric_name=f"{label}_token_budget_pct",
                    metric_value=round(pct * 100, 1),
                    threshold=self.cfg.critical_at_pct * 100,
                    message=f"{label.capitalize()} token budget at {pct*100:.1f}% ({used:,}/{budget:,}).",
                ))
            elif pct >= self.cfg.warn_at_pct:
                alerts.append(AlertRecord(
                    trace_id=trace_id, severity=AlertSeverity.WARNING,
                    metric_name=f"{label}_token_budget_pct",
                    metric_value=round(pct * 100, 1),
                    threshold=self.cfg.warn_at_pct * 100,
                    message=f"{label.capitalize()} token budget at {pct*100:.1f}%.",
                ))
        return alerts

    @staticmethod
    def _start_of_day() -> float:
        import datetime
        today = datetime.date.today()
        return float(datetime.datetime(today.year, today.month, today.day).timestamp())
