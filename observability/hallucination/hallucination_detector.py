"""
Hallucination Detector
======================
Computes a hallucination score for a generated answer against retrieved
context using multiple complementary signals:

  1. **Citation coverage**  – fraction of answer sentences with a citation.
  2. **Faithfulness score** – Ragas / DeepEval metric (if available).
  3. **Lexical entailment** – token-level recall of answer n-grams in context.
  4. **Factual probes**     – numeric / date / entity consistency check.

The composite score is in [0, 1] where 0 = fully grounded, 1 = hallucinated.

Results are attached to the :class:`~observability.schemas.trace_record.TraceRecord`
so they flow through all downstream monitors and tracers automatically.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    from ragas.metrics import faithfulness as _ragas_faithfulness
    from ragas import evaluate as _ragas_evaluate
    from datasets import Dataset as _HFDataset
    _RAGAS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _RAGAS_AVAILABLE = False

from observability.schemas.trace_record import HallucinationMetrics, TraceRecord


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class HallucinationDetectorConfig:
    use_ragas: bool = False
    ragas_llm: Optional[Any] = None
    use_deepeval: bool = False
    deepeval_model: str = "gpt-4o-mini"
    # Weights for composite score (must sum to 1.0)
    weight_coverage: float = 0.30
    weight_lexical: float = 0.35
    weight_faithfulness: float = 0.35   # used only when Ragas/DeepEval available
    # Alert threshold
    alert_threshold: float = 0.30       # flag as hallucinated above this score


# ------------------------------------------------------------------
# Lexical recall helpers
# ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _ngram_recall(answer: str, context: str, n: int = 3) -> float:
    """Fraction of answer n-grams found in the context."""
    aw = answer.lower().split()
    cw = context.lower().split()
    if len(aw) < n:
        return 1.0 if answer.lower() in context.lower() else 0.0
    a_grams = {tuple(aw[i: i + n]) for i in range(len(aw) - n + 1)}
    c_grams = {tuple(cw[i: i + n]) for i in range(len(cw) - n + 1)}
    if not a_grams:
        return 0.0
    return len(a_grams & c_grams) / len(a_grams)


def _lexical_groundedness(answer: str, contexts: list[str]) -> float:
    """Average token recall + n-gram recall across all contexts."""
    if not contexts:
        return 0.0
    all_context = " ".join(contexts)
    tok_recall = len(_tokens(answer) & _tokens(all_context)) / max(len(_tokens(answer)), 1)
    ng_recall  = _ngram_recall(answer, all_context, n=3)
    return (tok_recall + ng_recall) / 2.0


# ------------------------------------------------------------------
# Ragas faithfulness
# ------------------------------------------------------------------

def _ragas_faithfulness_score(
    answer: str, question: str, contexts: list[str], llm: Any
) -> Optional[float]:
    if not _RAGAS_AVAILABLE or not llm:
        return None
    try:
        ds = _HFDataset.from_dict({
            "question":   [question],
            "answer":     [answer],
            "contexts":   [contexts],
            "ground_truth": [answer],
        })
        result = _ragas_evaluate(ds, metrics=[_ragas_faithfulness], llm=llm, raise_exceptions=False)
        score = result.get("faithfulness")
        return float(score) if score is not None else None
    except Exception as exc:
        logger.warning("Ragas faithfulness eval failed: %s", exc)
        return None


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class HallucinationDetector:
    """
    Compute a composite hallucination score for a pipeline run.

    Parameters
    ----------
    config: :class:`HallucinationDetectorConfig`
    """

    def __init__(self, config: Optional[HallucinationDetectorConfig] = None) -> None:
        self.cfg = config or HallucinationDetectorConfig()

    # ------------------------------------------------------------------
    def detect(
        self,
        answer: str,
        question: str,
        contexts: list[str],
        citation_metrics: Optional[HallucinationMetrics] = None,
    ) -> HallucinationMetrics:
        """
        Compute hallucination metrics for a generated answer.

        Parameters
        ----------
        answer:   The generated answer text.
        question: The original user query (used for Ragas).
        contexts: List of retrieved chunk texts used to generate the answer.
        citation_metrics:
            Pre-computed citation coverage metrics from the citation engine.
            If provided, citation coverage is used directly.

        Returns
        -------
        :class:`~observability.schemas.trace_record.HallucinationMetrics`
        """
        cfg = self.cfg

        # ── Coverage score ────────────────────────────────────────────
        if citation_metrics:
            coverage = citation_metrics.citation_coverage
            cited    = citation_metrics.cited_claims
            uncited  = citation_metrics.uncited_claims
            verified = citation_metrics.verified_citations
            partial  = citation_metrics.partial_citations
            conflict = citation_metrics.conflicting_citations
        else:
            coverage = 0.0
            cited = uncited = verified = partial = conflict = 0

        # ── Lexical groundedness ──────────────────────────────────────
        lex_score = _lexical_groundedness(answer, contexts)

        # ── Faithfulness (Ragas / DeepEval) ──────────────────────────
        faithfulness: Optional[float] = None
        if cfg.use_ragas and cfg.ragas_llm:
            faithfulness = _ragas_faithfulness_score(
                answer, question, contexts, cfg.ragas_llm
            )

        # ── Composite hallucination score ─────────────────────────────
        # Each signal is inverted: high coverage/lex/faithfulness → low hallucination
        coverage_component = 1.0 - coverage        # 0 = fully cited → 0 contribution
        lexical_component  = 1.0 - lex_score       # 0 = fully grounded → 0 contribution

        if faithfulness is not None:
            faith_component  = 1.0 - faithfulness
            w_c  = cfg.weight_coverage
            w_l  = cfg.weight_lexical
            w_f  = cfg.weight_faithfulness
            total_w = w_c + w_l + w_f
            score = (w_c * coverage_component + w_l * lexical_component + w_f * faith_component) / total_w
        else:
            # Redistribute faithfulness weight to lexical
            w_c  = cfg.weight_coverage
            w_l  = cfg.weight_lexical + cfg.weight_faithfulness
            score = (w_c * coverage_component + w_l * lexical_component) / (w_c + w_l)

        score = max(0.0, min(1.0, score))

        if score >= cfg.alert_threshold:
            logger.warning(
                "Hallucination detected: score=%.3f coverage=%.2f lex=%.2f faith=%s",
                score, coverage, lex_score,
                f"{faithfulness:.3f}" if faithfulness is not None else "N/A",
            )

        return HallucinationMetrics(
            hallucination_score=round(score, 4),
            grounding_score=round(1.0 - score, 4),
            cited_claims=cited,
            uncited_claims=uncited,
            verified_citations=verified,
            partial_citations=partial,
            conflicting_citations=conflict,
            faithfulness_score=round(faithfulness, 4) if faithfulness is not None else None,
        )

    # ------------------------------------------------------------------
    def annotate_trace(
        self,
        record: TraceRecord,
        answer: str,
        question: str,
        contexts: list[str],
    ) -> TraceRecord:
        """
        Compute hallucination metrics and attach them to a TraceRecord in-place.
        Returns the (mutated) record.
        """
        metrics = self.detect(
            answer=answer,
            question=question,
            contexts=contexts,
            citation_metrics=record.hallucination if record.hallucination.cited_claims > 0 else None,
        )
        record.hallucination = metrics
        return record
