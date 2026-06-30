"""
evaluation_pipeline.py
----------------------
End-to-end evaluation pipeline.

Flow::

    Test dataset (queries + ground truth)
          ↓
    RAG pipeline invocation (retrieval + generation)
          ↓
    Retrieval metric calculation (Recall@K, MRR, NDCG)
          ↓
    Generation metric calculation (Faithfulness, Relevancy, Precision)
          ↓
    EvaluationReport aggregation
          ↓
    MetricsReport (text + markdown)
          ↓
    EvaluationDashboard (PNG charts)

The pipeline is decoupled from any specific RAG implementation through a
callable protocol: the caller supplies ``rag_fn(query) → RAGResult``.
"""

from __future__ import annotations

import json
import logging
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evaluation.generation.answer_relevancy import BaseAnswerRelevancyEvaluator
from evaluation.generation.context_precision import BaseContextPrecisionEvaluator
from evaluation.generation.faithfulness import BaseFaithfulnessEvaluator
from evaluation.reports.evaluation_dashboard import EvaluationDashboard
from evaluation.reports.metrics_report import MetricsReport
from evaluation.retrieval.mrr import MeanReciprocalRank
from evaluation.retrieval.ndcg import NDCG
from evaluation.retrieval.recall_at_k import RecallAtK
from evaluation.schemas.evaluation_result import (
    EvaluationReport,
    EvaluationResult,
    EvaluationStatus,
    GenerationScores,
    RetrievalScores,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RAG result protocol
# ---------------------------------------------------------------------------


@dataclass
class RAGResult:
    """
    Minimal typed result that the RAG pipeline must return per query.

    Adapt this to wrap your :class:`RetrievalResponse` + :class:`AnswerResponse`.
    """

    answer: str
    retrieved_chunk_ids: List[str]          # ordered, highest-rank first
    context_chunks: List[str]               # raw text of retrieved chunks
    latency_ms: Optional[float] = None


# Callable type alias
RAGFn = Callable[[str], RAGResult]


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass
class EvalPipelineConfig:
    k: int = 5
    run_id: Optional[str] = None
    pipeline_version: Optional[str] = None

    # Evaluator instances (None = skip that metric)
    faithfulness_evaluator: Optional[BaseFaithfulnessEvaluator] = None
    answer_relevancy_evaluator: Optional[BaseAnswerRelevancyEvaluator] = None
    context_precision_evaluator: Optional[BaseContextPrecisionEvaluator] = None

    # Output
    output_dir: str = "evaluation/output"
    save_report_json: bool = True
    save_dashboard: bool = True

    # Error handling
    skip_on_rag_error: bool = True


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class EvaluationPipeline:
    """
    Orchestrates evaluation of a RAG pipeline against a labelled test set.

    Parameters
    ----------
    rag_fn:
        Callable that accepts a query string and returns a :class:`RAGResult`.
    config:
        :class:`EvalPipelineConfig`.
    """

    def __init__(
        self,
        rag_fn: RAGFn,
        config: Optional[EvalPipelineConfig] = None,
    ) -> None:
        self._rag = rag_fn
        self._cfg = config or EvalPipelineConfig()

        k = self._cfg.k
        self._recall = RecallAtK(k=k)
        self._mrr    = MeanReciprocalRank()
        self._ndcg   = NDCG(k=k)
        self._report_builder = MetricsReport(
            pipeline_version=self._cfg.pipeline_version
        )
        self._dashboard = EvaluationDashboard(output_dir=self._cfg.output_dir)

        logger.info(
            "EvaluationPipeline ready (k=%d, run_id=%s).",
            k,
            self._cfg.run_id or "auto",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        queries: List[Dict[str, Any]],
        ground_truths: List[Dict[str, Any]],
    ) -> EvaluationReport:
        """
        Run the full evaluation.

        Parameters
        ----------
        queries:
            List of dicts with at minimum ``query_id`` and ``query``.
        ground_truths:
            List of dicts with ``query_id``, ``relevant_chunk_ids``,
            ``ground_truth_answer``, and optionally ``relevance_grades``.

        Returns
        -------
        EvaluationReport
        """
        run_id = self._cfg.run_id or f"eval-{uuid.uuid4().hex[:8]}"
        gt_map: Dict[str, Dict] = {gt["query_id"]: gt for gt in ground_truths}
        results: List[EvaluationResult] = []

        for query_item in queries:
            qid = query_item["query_id"]
            query_text = query_item["query"]
            gt = gt_map.get(qid, {})

            result = self._evaluate_single(query_item, gt)
            results.append(result)
            logger.debug(
                "Evaluated '%s': composite=%.4f  status=%s",
                qid,
                result.composite_score or 0.0,
                result.status,
            )

        report = self._report_builder.build(results, k=self._cfg.k, run_id=run_id)

        # Print text summary
        print(self._report_builder.render_text(report))

        # Save JSON
        if self._cfg.save_report_json:
            self._save_json(report)

        # Save dashboard
        if self._cfg.save_dashboard:
            try:
                self._dashboard.render(report)
            except Exception as exc:
                logger.warning("Dashboard rendering failed: %s", exc)

        return report

    # ------------------------------------------------------------------

    def run_from_files(
        self,
        queries_path: str,
        ground_truth_path: str,
    ) -> EvaluationReport:
        """Load test set from JSON files and run evaluation."""
        with open(queries_path) as f:
            queries = json.load(f)
        with open(ground_truth_path) as f:
            ground_truths = json.load(f)
        return self.run(queries, ground_truths)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate_single(
        self,
        query_item: Dict[str, Any],
        gt: Dict[str, Any],
    ) -> EvaluationResult:
        qid = query_item["query_id"]
        query_text = query_item["query"]
        relevant_ids: List[str] = gt.get("relevant_chunk_ids", [])
        relevance_grades: Dict[str, int] = gt.get("relevance_grades", {})
        ground_truth_answer: Optional[str] = gt.get("ground_truth_answer")

        # --- Call RAG pipeline ---
        rag_result: Optional[RAGResult] = None
        try:
            rag_result = self._rag(query_text)
        except Exception as exc:
            logger.error("RAG call failed for '%s': %s", qid, exc)
            if self._cfg.skip_on_rag_error:
                return EvaluationResult(
                    query_id=qid,
                    query=query_text,
                    status=EvaluationStatus.ERROR,
                    error_message=traceback.format_exc(),
                    ground_truth_answer=ground_truth_answer,
                )
            raise

        retrieved = rag_result.retrieved_chunk_ids
        context   = rag_result.context_chunks
        answer    = rag_result.answer

        # --- Retrieval metrics ---
        ret_scores = RetrievalScores(
            recall_at_k=self._recall.score(retrieved, relevant_ids),
            mrr=self._mrr.reciprocal_rank(retrieved, relevant_ids),
            ndcg=(
                self._ndcg.score(retrieved, relevance_grades)
                if relevance_grades
                else self._ndcg.score_from_sets(retrieved, relevant_ids)
            ),
            k=self._cfg.k,
            retrieved_ids=retrieved,
            relevant_ids=relevant_ids,
        )

        # --- Generation metrics ---
        faith = self._safe_eval(
            self._cfg.faithfulness_evaluator,
            "score",
            answer,
            context,
        )
        ar = self._safe_eval(
            self._cfg.answer_relevancy_evaluator,
            "score",
            query_text,
            answer,
        )
        cp = self._safe_eval(
            self._cfg.context_precision_evaluator,
            "score",
            query_text,
            context,
        )

        gen_scores = GenerationScores(
            faithfulness=faith,
            answer_relevancy=ar,
            context_precision=cp,
        )

        return EvaluationResult(
            query_id=qid,
            query=query_text,
            answer=answer,
            ground_truth_answer=ground_truth_answer,
            retrieval=ret_scores,
            generation=gen_scores,
            status=EvaluationStatus.PASS,
            latency_ms=rag_result.latency_ms,
        )

    @staticmethod
    def _safe_eval(evaluator, method: str, *args) -> Optional[float]:
        if evaluator is None:
            return None
        try:
            return getattr(evaluator, method)(*args)
        except Exception as exc:
            logger.warning("Evaluator %s.%s failed: %s", type(evaluator).__name__, method, exc)
            return None

    def _save_json(self, report: EvaluationReport) -> None:
        out = Path(self._cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{report.run_id}_report.json"
        with open(path, "w") as f:
            f.write(report.model_dump_json(indent=2))
        logger.info("Report saved to '%s'.", path)
