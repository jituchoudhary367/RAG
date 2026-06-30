"""
metrics_report.py
-----------------
Aggregates per-query :class:`EvaluationResult` objects into an
:class:`EvaluationReport` with macro-averaged metrics, standard
deviations, percentile analysis, and failure classification.

Produces both a machine-readable Pydantic object and a human-readable
console / markdown summary.
"""

from __future__ import annotations

import logging
import statistics
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from evaluation.schemas.evaluation_result import (
    AggregateMetrics,
    EvaluationReport,
    EvaluationResult,
    EvaluationStatus,
)

logger = logging.getLogger(__name__)

# Thresholds that define a "pass" at the aggregate level
_DEFAULT_THRESHOLDS: Dict[str, float] = {
    "recall_at_k": 0.70,
    "mrr": 0.65,
    "ndcg": 0.70,
    "faithfulness": 0.80,
    "answer_relevancy": 0.75,
    "context_precision": 0.70,
}


class MetricsReport:
    """
    Build and render evaluation reports.

    Parameters
    ----------
    thresholds:
        Per-metric pass/fail thresholds used to classify aggregate scores.
    pipeline_version:
        Optional version tag embedded in the report.
    """

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        pipeline_version: Optional[str] = None,
    ) -> None:
        self.thresholds = thresholds or _DEFAULT_THRESHOLDS
        self.pipeline_version = pipeline_version

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        results: List[EvaluationResult],
        k: int = 5,
        run_id: Optional[str] = None,
    ) -> EvaluationReport:
        """
        Aggregate *results* into an :class:`EvaluationReport`.

        Parameters
        ----------
        results:
            Per-query evaluation results.
        k:
            The K value used in Recall@K and NDCG@K.
        run_id:
            Optional run identifier; auto-generated when not supplied.

        Returns
        -------
        EvaluationReport
        """
        rid = run_id or f"eval-{uuid.uuid4().hex[:8]}"
        aggregate = self._aggregate(results)

        report = EvaluationReport(
            run_id=rid,
            k=k,
            aggregate=aggregate,
            results=results,
            pipeline_version=self.pipeline_version,
            metadata={"thresholds": self.thresholds},
        )
        logger.info(
            "Report '%s': %d queries | pass_rate=%.2f%% | composite=%.4f",
            rid,
            report.total_queries,
            report.pass_rate * 100,
            aggregate.composite_score or 0.0,
        )
        return report

    def render_text(self, report: EvaluationReport) -> str:
        """Return a human-readable plain-text summary."""
        a = report.aggregate
        lines = [
            "=" * 60,
            f"Evaluation Report  |  run_id: {report.run_id}",
            f"Created : {report.created_at.strftime('%Y-%m-%d %H:%M UTC')}",
            f"Queries : {report.total_queries}  "
            f"(pass={report.passed}, fail={report.failed}, error={report.errors})",
            f"Pass rate: {report.pass_rate * 100:.1f}%",
            "-" * 60,
            "Retrieval Metrics",
        ]

        def _fmt(name: str, val: Optional[float], std: Optional[float]) -> str:
            threshold = self.thresholds.get(name)
            flag = ""
            if val is not None and threshold is not None:
                flag = " ✓" if val >= threshold else " ✗"
            v = f"{val:.4f}" if val is not None else "N/A"
            s = f" ± {std:.4f}" if std is not None else ""
            return f"  {name:<22} {v}{s}{flag}"

        lines += [
            _fmt("Recall@K",          a.recall_at_k,          a.recall_at_k_std),
            _fmt("MRR",               a.mrr,                  a.mrr_std),
            _fmt("NDCG@K",            a.ndcg,                 a.ndcg_std),
            "-" * 60,
            "Generation Metrics",
            _fmt("Faithfulness",      a.faithfulness,         a.faithfulness_std),
            _fmt("Answer Relevancy",  a.answer_relevancy,     a.answer_relevancy_std),
            _fmt("Context Precision", a.context_precision,    a.context_precision_std),
            "-" * 60,
            f"  {'Composite Score':<22} "
            f"{a.composite_score:.4f}" if a.composite_score is not None else "  Composite Score         N/A",
            "=" * 60,
        ]
        return "
".join(lines)

    def render_markdown(self, report: EvaluationReport) -> str:
        """Return a GitHub-flavoured Markdown summary table."""
        a = report.aggregate

        def _row(metric: str, val: Optional[float], std: Optional[float]) -> str:
            threshold = self.thresholds.get(metric.lower().replace(" ", "_").replace("@k", "_at_k"))
            status = ""
            if val is not None and threshold is not None:
                status = "✅" if val >= threshold else "❌"
            v = f"{val:.4f}" if val is not None else "—"
            s = f"{std:.4f}" if std is not None else "—"
            return f"| {metric} | {v} | {s} | {status} |"

        rows = [
            _row("Recall@K",          a.recall_at_k,       a.recall_at_k_std),
            _row("MRR",               a.mrr,               a.mrr_std),
            _row("NDCG@K",            a.ndcg,              a.ndcg_std),
            _row("Faithfulness",      a.faithfulness,      a.faithfulness_std),
            _row("Answer Relevancy",  a.answer_relevancy,  a.answer_relevancy_std),
            _row("Context Precision", a.context_precision, a.context_precision_std),
        ]
        composite = f"{a.composite_score:.4f}" if a.composite_score is not None else "—"

        return "
".join([
            f"## Evaluation Report — `{report.run_id}`",
            f"**Queries**: {report.total_queries} | "
            f"**Pass rate**: {report.pass_rate * 100:.1f}% | "
            f"**Composite**: {composite}",
            "",
            "| Metric | Mean | Std | Status |",
            "|--------|------|-----|--------|",
            *rows,
        ])

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _aggregate(self, results: List[EvaluationResult]) -> AggregateMetrics:
        def _stats(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
            if not values:
                return None, None
            arr = np.array(values, dtype=np.float64)
            return round(float(arr.mean()), 4), round(float(arr.std()), 4)

        def _collect(attr_chain: List[str]) -> List[float]:
            out = []
            for r in results:
                obj = r
                for attr in attr_chain:
                    obj = getattr(obj, attr, None)
                    if obj is None:
                        break
                if obj is not None:
                    out.append(float(obj))
            return out

        rak, rak_std       = _stats(_collect(["retrieval", "recall_at_k"]))
        mrr, mrr_std       = _stats(_collect(["retrieval", "mrr"]))
        ndcg, ndcg_std     = _stats(_collect(["retrieval", "ndcg"]))
        faith, faith_std   = _stats(_collect(["generation", "faithfulness"]))
        ar, ar_std         = _stats(_collect(["generation", "answer_relevancy"]))
        cp, cp_std         = _stats(_collect(["generation", "context_precision"]))

        all_vals = [v for v in [rak, mrr, ndcg, faith, ar, cp] if v is not None]
        composite = round(sum(all_vals) / len(all_vals), 4) if all_vals else None

        return AggregateMetrics(
            recall_at_k=rak,           recall_at_k_std=rak_std,
            mrr=mrr,                   mrr_std=mrr_std,
            ndcg=ndcg,                 ndcg_std=ndcg_std,
            faithfulness=faith,        faithfulness_std=faith_std,
            answer_relevancy=ar,       answer_relevancy_std=ar_std,
            context_precision=cp,      context_precision_std=cp_std,
            composite_score=composite,
        )
