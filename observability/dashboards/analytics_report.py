"""
Analytics Report Generator
===========================
Produces structured analytics reports from accumulated TraceRecord data.

Report types
------------
  • ``daily``   – 24-hour aggregation of all KPIs
  • ``hourly``  – rolling 1-hour snapshot
  • ``custom``  – caller-supplied time window

Output formats
--------------
  • ``dict``    – raw Python dict (default)
  • ``json``    – JSON string
  • ``markdown`` – human-readable Markdown table report
  • ``html``    – HTML report for email / web rendering
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)

from observability.schemas.trace_record import TraceRecord, TraceStatus


# ------------------------------------------------------------------
# Enums
# ------------------------------------------------------------------

class ReportPeriod(Enum):
    HOURLY = auto()
    DAILY  = auto()
    CUSTOM = auto()


class ReportFormat(Enum):
    DICT     = auto()
    JSON     = auto()
    MARKDOWN = auto()
    HTML     = auto()


# ------------------------------------------------------------------
# Aggregated KPIs
# ------------------------------------------------------------------

@dataclass
class ReportKPIs:
    period_label: str
    start_ts: float
    end_ts: float
    total_requests: int = 0
    success_count: int = 0
    failure_count: int = 0
    failure_rate: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_cost_per_req: float = 0.0
    avg_retrieved_chunks: float = 0.0
    avg_hallucination_score: float = 0.0
    avg_retrieval_score: float = 0.0
    total_cited_claims: int = 0
    total_uncited_claims: int = 0
    # Model breakdown
    model_distribution: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "period":                 self.period_label,
            "start_ts":               self.start_ts,
            "end_ts":                 self.end_ts,
            "total_requests":         self.total_requests,
            "success_count":          self.success_count,
            "failure_count":          self.failure_count,
            "failure_rate_pct":       round(self.failure_rate * 100, 2),
            "avg_latency_ms":         round(self.avg_latency_ms, 1),
            "p50_latency_ms":         round(self.p50_latency_ms, 1),
            "p95_latency_ms":         round(self.p95_latency_ms, 1),
            "p99_latency_ms":         round(self.p99_latency_ms, 1),
            "max_latency_ms":         round(self.max_latency_ms, 1),
            "total_tokens":           self.total_tokens,
            "total_cost_usd":         round(self.total_cost_usd, 4),
            "avg_cost_per_req_usd":   round(self.avg_cost_per_req, 6),
            "avg_retrieved_chunks":   round(self.avg_retrieved_chunks, 1),
            "avg_hallucination_score": round(self.avg_hallucination_score, 4),
            "avg_retrieval_score":    round(self.avg_retrieval_score, 4),
            "total_cited_claims":     self.total_cited_claims,
            "total_uncited_claims":   self.total_uncited_claims,
            "model_distribution":     self.model_distribution,
        }


# ------------------------------------------------------------------
# Percentile helper
# ------------------------------------------------------------------

def _pct(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sd = sorted(data)
    n  = len(sd)
    idx = (p / 100) * (n - 1)
    lo, hi = int(idx), min(int(idx) + 1, n - 1)
    return sd[lo] + (idx - lo) * (sd[hi] - sd[lo])


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------

def _aggregate(records: list[TraceRecord], label: str, start: float, end: float) -> ReportKPIs:
    latencies, costs, tokens, chunks, halluc, retrieval = [], [], [], [], [], []
    success = failure = cited = uncited = 0
    models: dict[str, int] = {}

    for r in records:
        if not (start <= r.created_at < end):
            continue
        latencies.append(r.latency_ms)
        costs.append(r.cost_usd)
        tokens.append(r.token_usage.total_tokens)
        chunks.append(r.retrieval.retrieved_chunks)
        halluc.append(r.hallucination.hallucination_score)
        retrieval.append(r.retrieval.top_final_score)
        cited   += r.hallucination.cited_claims
        uncited += r.hallucination.uncited_claims
        if r.status == TraceStatus.SUCCESS:
            success += 1
        else:
            failure += 1
        model = r.llm_model or "unknown"
        models[model] = models.get(model, 0) + 1

    total = len(latencies)
    return ReportKPIs(
        period_label=label,
        start_ts=start,
        end_ts=end,
        total_requests=total,
        success_count=success,
        failure_count=failure,
        failure_rate=failure / max(total, 1),
        avg_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        p50_latency_ms=_pct(latencies, 50),
        p95_latency_ms=_pct(latencies, 95),
        p99_latency_ms=_pct(latencies, 99),
        max_latency_ms=max(latencies) if latencies else 0.0,
        total_tokens=sum(tokens),
        total_cost_usd=sum(costs),
        avg_cost_per_req=sum(costs) / max(total, 1),
        avg_retrieved_chunks=statistics.mean(chunks) if chunks else 0.0,
        avg_hallucination_score=statistics.mean(halluc) if halluc else 0.0,
        avg_retrieval_score=statistics.mean(retrieval) if retrieval else 0.0,
        total_cited_claims=cited,
        total_uncited_claims=uncited,
        model_distribution=models,
    )


# ------------------------------------------------------------------
# Markdown / HTML renderers
# ------------------------------------------------------------------

def _render_markdown(kpis: ReportKPIs) -> str:
    d = kpis.to_dict()
    lines = [
        f"# RAG Pipeline Analytics Report",
        f"**Period:** {d['period']}",
        "",
        "## Volume",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total Requests | {d['total_requests']:,} |",
        f"| Success | {d['success_count']:,} |",
        f"| Failures | {d['failure_count']:,} |",
        f"| Failure Rate | {d['failure_rate_pct']:.2f}% |",
        "",
        "## Latency",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Avg | {d['avg_latency_ms']:.0f} ms |",
        f"| P50 | {d['p50_latency_ms']:.0f} ms |",
        f"| P95 | {d['p95_latency_ms']:.0f} ms |",
        f"| P99 | {d['p99_latency_ms']:.0f} ms |",
        f"| Max | {d['max_latency_ms']:.0f} ms |",
        "",
        "## Cost & Tokens",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total Tokens | {d['total_tokens']:,} |",
        f"| Total Cost | ${d['total_cost_usd']:.4f} |",
        f"| Avg Cost/Req | ${d['avg_cost_per_req_usd']:.6f} |",
        "",
        "## Quality",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Avg Retrieved Chunks | {d['avg_retrieved_chunks']:.1f} |",
        f"| Avg Retrieval Score | {d['avg_retrieval_score']:.4f} |",
        f"| Avg Hallucination Score | {d['avg_hallucination_score']:.4f} |",
        f"| Cited Claims | {d['total_cited_claims']:,} |",
        f"| Uncited Claims | {d['total_uncited_claims']:,} |",
    ]
    if d["model_distribution"]:
        lines += ["", "## Model Distribution", "| Model | Requests |", "|-------|----------|"]
        for model, count in sorted(d["model_distribution"].items(), key=lambda x: -x[1]):
            lines.append(f"| {model} | {count:,} |")
    return "\n".join(lines)


def _render_html(kpis: ReportKPIs) -> str:
    md = _render_markdown(kpis)
    # Simple Markdown-to-HTML conversion (no external deps)
    html = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = "\n".join(
        f"<h1>{l[2:]}</h1>" if l.startswith("# ")
        else f"<h2>{l[3:]}</h2>" if l.startswith("## ")
        else f"<strong>{l[2:-2]}</strong>" if l.startswith("**") and l.endswith("**")
        else l
        for l in html.splitlines()
    )
    return f"<html><body style='font-family:sans-serif'>\n{html}\n</body></html>"


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class AnalyticsReport:
    """
    Generate period-based analytics reports from TraceRecord data.

    Usage
    -----
    ::

        report = AnalyticsReport(records)
        print(report.generate(ReportPeriod.DAILY, ReportFormat.MARKDOWN))
    """

    def __init__(self, records: Optional[list[TraceRecord]] = None) -> None:
        self._records: list[TraceRecord] = records or []

    def add(self, record: TraceRecord) -> None:
        self._records.append(record)

    def add_batch(self, records: list[TraceRecord]) -> None:
        self._records.extend(records)

    # ------------------------------------------------------------------
    def generate(
        self,
        period: ReportPeriod = ReportPeriod.DAILY,
        fmt: ReportFormat = ReportFormat.DICT,
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
    ) -> str | dict:
        now = time.time()
        if period == ReportPeriod.HOURLY:
            start = now - 3600
            label = "Last 1 Hour"
        elif period == ReportPeriod.DAILY:
            start = now - 86400
            label = "Last 24 Hours"
        else:
            start = start_ts or (now - 3600)
            label = "Custom Window"
        end = end_ts or now

        kpis = _aggregate(self._records, label, start, end)

        if fmt == ReportFormat.JSON:
            return json.dumps(kpis.to_dict(), indent=2)
        if fmt == ReportFormat.MARKDOWN:
            return _render_markdown(kpis)
        if fmt == ReportFormat.HTML:
            return _render_html(kpis)
        return kpis.to_dict()

    def clear(self) -> None:
        self._records.clear()
