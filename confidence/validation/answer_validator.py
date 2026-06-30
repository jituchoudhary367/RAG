"""
validation/answer_validator.py

Post-generation answer validation: checks that a generated answer is
grounded in the provided evidence (hallucination prevention).

The validator uses lexical overlap (token-level F1) as a lightweight,
dependency-free grounding signal. When DeepEval is available it is used
as a stronger faithfulness check via the FaithfulnessMetric.
"""

from __future__ import annotations

import logging
import re
import string
from dataclasses import dataclass

from confidence.schemas.confidence_result import EvidenceItem

logger = logging.getLogger(__name__)

_DEFAULT_GROUNDING_THRESHOLD = 0.15   # minimum token-F1 to consider answer grounded
_DEFAULT_MIN_ANSWER_WORDS = 3


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    grounding_score: float          # lexical token-F1 in [0, 1]
    faithfulness_score: float | None  # DeepEval score when available
    issues: list[str]


class AnswerValidator:
    """
    Validates that a generated answer is grounded in retrieved evidence.

    Strategy
    --------
    1. **Lexical grounding** (always-on): computes token-level F1 between the
       answer tokens and the union of all evidence tokens.  A low score
       indicates the answer introduces vocabulary not present in the evidence.

    2. **DeepEval faithfulness** (optional): when ``use_deepeval=True`` and
       DeepEval is installed, the FaithfulnessMetric is run for a stronger
       semantic faithfulness check.

    Args:
        grounding_threshold:  Minimum token-F1 score to pass lexical check.
        min_answer_words:     Answers shorter than this are rejected as empty.
        use_deepeval:         Enable DeepEval faithfulness metric when available.
        deepeval_threshold:   Minimum DeepEval faithfulness score to pass.
    """

    def __init__(
        self,
        grounding_threshold: float = _DEFAULT_GROUNDING_THRESHOLD,
        min_answer_words: int = _DEFAULT_MIN_ANSWER_WORDS,
        use_deepeval: bool = False,
        deepeval_threshold: float = 0.5,
    ) -> None:
        self.grounding_threshold = grounding_threshold
        self.min_answer_words = min_answer_words
        self.use_deepeval = use_deepeval
        self.deepeval_threshold = deepeval_threshold

    def validate(
        self,
        query: str,
        answer: str,
        evidence: list[EvidenceItem],
    ) -> ValidationResult:
        """
        Validate *answer* against *evidence*.

        Args:
            query:    The original user query.
            answer:   The LLM-generated answer to validate.
            evidence: Evidence chunks used to generate the answer.

        Returns:
            :class:`ValidationResult` with pass/fail and individual scores.
        """
        issues: list[str] = []

        # Basic sanity check
        if len(answer.split()) < self.min_answer_words:
            issues.append(
                f"Answer too short ({len(answer.split())} words, "
                f"minimum {self.min_answer_words})"
            )
            return ValidationResult(
                passed=False,
                grounding_score=0.0,
                faithfulness_score=None,
                issues=issues,
            )

        # 1 — Lexical grounding
        grounding = self._lexical_grounding(answer, evidence)
        if grounding < self.grounding_threshold:
            issues.append(
                f"Low lexical grounding score ({grounding:.4f} < "
                f"{self.grounding_threshold}): answer may introduce unsupported claims"
            )

        # 2 — DeepEval faithfulness (optional)
        faithfulness: float | None = None
        if self.use_deepeval:
            faithfulness = self._deepeval_faithfulness(query, answer, evidence)
            if faithfulness is not None and faithfulness < self.deepeval_threshold:
                issues.append(
                    f"DeepEval faithfulness score ({faithfulness:.4f}) below "
                    f"threshold ({self.deepeval_threshold})"
                )

        passed = (
            grounding >= self.grounding_threshold
            and (
                faithfulness is None
                or faithfulness >= self.deepeval_threshold
            )
        )

        logger.info(
            "AnswerValidator | passed=%s grounding=%.4f faithfulness=%s issues=%d",
            passed,
            grounding,
            f"{faithfulness:.4f}" if faithfulness is not None else "N/A",
            len(issues),
        )
        return ValidationResult(
            passed=passed,
            grounding_score=grounding,
            faithfulness_score=faithfulness,
            issues=issues,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenise(text: str) -> set[str]:
        """Lowercase, strip punctuation, return token set."""
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return set(text.split())

    def _lexical_grounding(
        self, answer: str, evidence: list[EvidenceItem]
    ) -> float:
        answer_tokens = self._tokenise(answer)
        evidence_tokens: set[str] = set()
        for e in evidence:
            evidence_tokens.update(self._tokenise(e.text))

        if not answer_tokens or not evidence_tokens:
            return 0.0

        overlap = answer_tokens & evidence_tokens
        precision = len(overlap) / len(answer_tokens)
        recall = len(overlap) / len(evidence_tokens)

        if precision + recall == 0.0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)
        return round(f1, 6)

    def _deepeval_faithfulness(
        self,
        query: str,
        answer: str,
        evidence: list[EvidenceItem],
    ) -> float | None:
        try:
            from deepeval import evaluate  # type: ignore[import]
            from deepeval.metrics import FaithfulnessMetric  # type: ignore[import]
            from deepeval.test_case import LLMTestCase  # type: ignore[import]

            context = [e.text for e in evidence]
            test_case = LLMTestCase(
                input=query,
                actual_output=answer,
                retrieval_context=context,
            )
            metric = FaithfulnessMetric(threshold=self.deepeval_threshold)
            metric.measure(test_case)
            return float(metric.score)
        except ImportError:
            logger.debug("DeepEval not installed; skipping faithfulness metric")
            return None
        except Exception as exc:
            logger.warning("DeepEval faithfulness check failed: %s", exc)
            return None
