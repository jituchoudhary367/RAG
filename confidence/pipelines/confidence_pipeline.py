"""
pipelines/confidence_pipeline.py

End-to-end confidence scoring pipeline:

    Retrieved Evidence
        → Evidence Validation   (EvidenceChecker)
        → Confidence Scoring    (ConfidenceCalculator)
        → Decision Routing      (AnswerPolicy)
        → Refusal Message       (RefusalPolicy)
        → ConfidenceResult
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from confidence.policies.answer_policy import AnswerPolicy
from confidence.policies.refusal_policy import RefusalPolicy
from confidence.schemas.confidence_result import (
    ConfidenceRequest,
    ConfidenceResult,
    ConfidenceWeights,
    Decision,
    ScoreBreakdown,
)
from confidence.scoring.confidence_calculator import ConfidenceCalculator
from confidence.scoring.freshness_score import FreshnessScorer
from confidence.scoring.retrieval_score import RetrievalScoreAggregator
from confidence.scoring.source_quality import SourceQualityScorer
from confidence.validation.evidence_checker import EvidenceChecker

logger = logging.getLogger(__name__)


class ConfidencePipeline:
    """
    Orchestrates all confidence scoring stages for a single query.

    Pipeline stages
    ---------------
    1. **Evidence validation** — filters noise, checks minimum quality.
    2. **Confidence scoring** — computes retrieval, rerank, source quality,
       and freshness sub-scores, then fuses them via the weighted formula.
    3. **Decision routing** — applies threshold policy to decide
       ANSWER / ESCALATE / REFUSE.
    4. **Refusal messaging** — attaches the appropriate user-facing message
       for non-answer decisions.

    Args:
        evidence_checker:       Validates and filters raw evidence.
        confidence_calculator:  Computes composite confidence score.
        answer_policy:          Maps confidence → Decision.
        refusal_policy:         Produces refusal/escalation messages.
    """

    def __init__(
        self,
        evidence_checker: Optional[EvidenceChecker] = None,
        confidence_calculator: Optional[ConfidenceCalculator] = None,
        answer_policy: Optional[AnswerPolicy] = None,
        refusal_policy: Optional[RefusalPolicy] = None,
    ) -> None:
        self.evidence_checker = evidence_checker or EvidenceChecker()
        self.confidence_calculator = confidence_calculator or ConfidenceCalculator()
        self.answer_policy = answer_policy or AnswerPolicy()
        self.refusal_policy = refusal_policy or RefusalPolicy()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        answer_threshold: float = 0.70,
        escalation_threshold: Optional[float] = None,
        weights: Optional[ConfidenceWeights] = None,
        half_life_days: float = 180,
        retrieval_alpha: float = 0.6,
        refusal_message: Optional[str] = None,
    ) -> "ConfidencePipeline":
        """
        Construct a fully configured pipeline from scalar parameters.

        Args:
            answer_threshold:     Confidence floor for answering.
            escalation_threshold: Optional escalation band lower bound.
            weights:              Score fusion weights (uses defaults if None).
            half_life_days:       Freshness decay half-life.
            retrieval_alpha:      Weight for max vs mean in retrieval aggregation.
            refusal_message:      Custom refusal message (uses default if None).

        Returns:
            Configured :class:`ConfidencePipeline`.
        """
        calculator = ConfidenceCalculator(
            retrieval_aggregator=RetrievalScoreAggregator(alpha=retrieval_alpha),
            source_quality_scorer=SourceQualityScorer(),
            freshness_scorer=FreshnessScorer(half_life_days=half_life_days),
        )
        policy = AnswerPolicy(
            answer_threshold=answer_threshold,
            escalation_threshold=escalation_threshold,
        )
        refusal = RefusalPolicy(
            **({"refusal_message": refusal_message} if refusal_message else {})
        )
        return cls(
            confidence_calculator=calculator,
            answer_policy=policy,
            refusal_policy=refusal,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, request: ConfidenceRequest) -> ConfidenceResult:
        """
        Execute the confidence pipeline for a single query.

        When evidence validation fails (insufficient or low-quality chunks),
        the pipeline immediately returns a REFUSE decision without computing
        a confidence score, assigning 0.0 to all sub-scores.

        Args:
            request: Validated :class:`ConfidenceRequest`.

        Returns:
            :class:`ConfidenceResult` with decision and full score breakdown.
        """
        t0 = time.perf_counter()

        logger.info(
            "ConfidencePipeline.run | query=%r evidence=%d",
            request.query[:80],
            len(request.evidence),
        )

        # Step 1 — Evidence validation
        check = self.evidence_checker.check(request.evidence)
        if not check.passed:
            logger.warning(
                "ConfidencePipeline: evidence check FAILED | issues=%s",
                check.issues,
            )
            zero_breakdown = ScoreBreakdown(
                retrieval_score=0.0,
                rerank_score=0.0,
                source_quality=0.0,
                freshness=0.0,
            )
            return ConfidenceResult(
                query=request.query,
                retrieval_score=0.0,
                rerank_score=0.0,
                source_quality=0.0,
                freshness=0.0,
                confidence=0.0,
                decision=Decision.REFUSE,
                refusal_message=self.refusal_policy.get_message(
                    Decision.REFUSE, request.query
                ),
                breakdown=zero_breakdown,
                evidence_count=0,
                answer_threshold=request.answer_threshold,
            )

        # Use the filtered subset for scoring
        valid_evidence = check.filtered_evidence

        # Step 2 — Confidence scoring
        confidence, breakdown = self.confidence_calculator.compute(
            valid_evidence, request.weights
        )

        # Step 3 — Decision routing
        # Honour per-request threshold; fall back to policy default
        policy = AnswerPolicy(
            answer_threshold=request.answer_threshold,
            escalation_threshold=request.escalation_threshold,
        )
        decision = policy.decide(confidence)

        # Step 4 — Refusal message
        refusal_message = self.refusal_policy.get_message(decision, request.query)

        elapsed = time.perf_counter() - t0
        logger.info(
            "ConfidencePipeline.run complete | confidence=%.4f decision=%s "
            "evidence_used=%d elapsed=%.3fs",
            confidence,
            decision.value,
            len(valid_evidence),
            elapsed,
        )

        return ConfidenceResult(
            query=request.query,
            retrieval_score=breakdown.retrieval_score,
            rerank_score=breakdown.rerank_score,
            source_quality=breakdown.source_quality,
            freshness=breakdown.freshness,
            confidence=confidence,
            decision=decision,
            refusal_message=refusal_message,
            breakdown=breakdown,
            evidence_count=len(valid_evidence),
            answer_threshold=request.answer_threshold,
        )
