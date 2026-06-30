"""
Citation Validator
==================
Verifies that each :class:`~citations.schemas.citation_result.Citation` is
genuinely grounded in its cited evidence.

Validation tiers (each is opt-in)
-----------------------------------
1. **Similarity threshold** – cosine similarity between claim and evidence
   embeddings; fast, no API calls.
2. **Token overlap**        – lexical F1 / n-gram precision; fully offline.
3. **Ragas faithfulness**   – uses the Ragas library's faithfulness scorer
   (requires an LLM judge).
4. **DeepEval**             – uses DeepEval's FaithfulnessMetric
   (alternative LLM-judge framework).

All tiers produce a :class:`~citations.schemas.citation_result.ValidationResult`
with a normalised ``faithfulness_score`` in [0, 1].
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    from ragas.metrics import faithfulness as _ragas_faithfulness
    from ragas import evaluate as _ragas_evaluate
    from datasets import Dataset as _HFDataset
    _RAGAS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _RAGAS_AVAILABLE = False

try:
    from deepeval.metrics import FaithfulnessMetric as _DEFaithfulness
    from deepeval.test_case import LLMTestCase as _DETestCase
    _DEEPEVAL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _DEEPEVAL_AVAILABLE = False

from citations.schemas.citation_result import (
    Citation,
    CitationStatus,
    ConfidenceLevel,
    ValidationResult,
    _confidence_from_score,
)

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class CitationValidatorConfig:
    # Similarity thresholds
    verified_threshold: float = 0.75
    partial_threshold: float = 0.45
    # Lexical overlap
    use_lexical_check: bool = True
    min_token_overlap: float = 0.15     # token F1 below this → flag as issue
    # Ragas
    use_ragas: bool = False
    ragas_llm: Optional[Any] = None     # LangChain LLM object
    # DeepEval
    use_deepeval: bool = False
    deepeval_model: str = "gpt-4o-mini"
    # Combined score weights
    similarity_weight: float = 0.5
    lexical_weight: float = 0.2
    faithfulness_weight: float = 0.3    # Ragas / DeepEval score


# ------------------------------------------------------------------
# Lexical helpers
# ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _token_f1(claim_toks: set[str], evid_toks: set[str]) -> float:
    if not claim_toks or not evid_toks:
        return 0.0
    overlap = len(claim_toks & evid_toks)
    p = overlap / len(evid_toks)
    r = overlap / len(claim_toks)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def _ngram_precision(claim: str, evidence: str, n: int = 3) -> float:
    """Precision of claim n-grams found in evidence."""
    words_c = claim.lower().split()
    words_e = evidence.lower().split()
    if len(words_c) < n:
        return 1.0 if claim.lower() in evidence.lower() else 0.0
    c_grams = {tuple(words_c[i: i + n]) for i in range(len(words_c) - n + 1)}
    e_grams = {tuple(words_e[i: i + n]) for i in range(len(words_e) - n + 1)}
    if not c_grams:
        return 0.0
    return len(c_grams & e_grams) / len(c_grams)


# ------------------------------------------------------------------
# Ragas faithfulness
# ------------------------------------------------------------------

def _ragas_score(claim_text: str, evidence_text: str, llm: Any) -> Optional[float]:
    if not _RAGAS_AVAILABLE:
        logger.debug("Ragas not installed – skipping faithfulness check.")
        return None
    try:
        dataset = _HFDataset.from_dict({
            "question":  ["Is this claim supported by the context?"],
            "answer":    [claim_text],
            "contexts":  [[evidence_text]],
            "ground_truth": [claim_text],
        })
        result = _ragas_evaluate(
            dataset,
            metrics=[_ragas_faithfulness],
            llm=llm,
            raise_exceptions=False,
        )
        score = result.get("faithfulness")
        return float(score) if score is not None else None
    except Exception as exc:
        logger.warning("Ragas evaluation failed: %s", exc)
        return None


# ------------------------------------------------------------------
# DeepEval faithfulness
# ------------------------------------------------------------------

def _deepeval_score(
    claim_text: str,
    evidence_text: str,
    model: str,
) -> Optional[float]:
    if not _DEEPEVAL_AVAILABLE:
        logger.debug("DeepEval not installed – skipping.")
        return None
    try:
        metric = _DEFaithfulness(model=model, threshold=0.5)
        test_case = _DETestCase(
            input="Is this claim supported?",
            actual_output=claim_text,
            retrieval_context=[evidence_text],
        )
        metric.measure(test_case)
        return metric.score
    except Exception as exc:
        logger.warning("DeepEval evaluation failed: %s", exc)
        return None


# ------------------------------------------------------------------
# Status resolution
# ------------------------------------------------------------------

def _resolve_status(
    combined: float,
    verified_thresh: float,
    partial_thresh: float,
    issues: list[str],
) -> CitationStatus:
    if "contradiction" in " ".join(issues).lower():
        return CitationStatus.CONFLICTING
    if combined >= verified_thresh:
        return CitationStatus.VERIFIED
    if combined >= partial_thresh:
        return CitationStatus.PARTIAL
    return CitationStatus.UNVERIFIED


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class CitationValidator:
    """
    Validate that citations are genuinely grounded in their evidence.

    Parameters
    ----------
    embedder:
        Object with ``.embed_query(text) → list[float]``.
        Required for similarity-based validation.
    config:
        :class:`CitationValidatorConfig`.
    """

    def __init__(
        self,
        embedder: Optional[Any] = None,
        config: Optional[CitationValidatorConfig] = None,
    ) -> None:
        self.embedder = embedder
        self.cfg = config or CitationValidatorConfig()

    # ------------------------------------------------------------------
    def validate(self, citation: Citation) -> ValidationResult:
        """
        Validate a single citation. Returns a :class:`ValidationResult`.
        """
        cfg = self.cfg
        claim_text = citation.claim.text
        evidence_text = citation.evidence.text
        issues: list[str] = []

        # ---- Tier 1: semantic similarity ----
        sim = citation.similarity   # pre-computed during evidence extraction
        if sim < cfg.partial_threshold:
            issues.append(
                f"Low similarity ({sim:.2f}) – claim may not be grounded in evidence."
            )

        # ---- Tier 2: lexical overlap ----
        lex = 0.0
        if cfg.use_lexical_check:
            ct = _tokens(claim_text)
            et = _tokens(evidence_text)
            lex = _token_f1(ct, et)
            ng = _ngram_precision(claim_text, evidence_text, n=3)
            lex = (lex + ng) / 2
            if lex < cfg.min_token_overlap:
                issues.append(
                    f"Low token overlap ({lex:.2f}) – evidence may not cover the claim."
                )

        # ---- Tier 3: Ragas faithfulness ----
        faithfulness: Optional[float] = None
        if cfg.use_ragas and cfg.ragas_llm:
            faithfulness = _ragas_score(claim_text, evidence_text, cfg.ragas_llm)

        # ---- Tier 4: DeepEval ----
        if faithfulness is None and cfg.use_deepeval:
            faithfulness = _deepeval_score(claim_text, evidence_text, cfg.deepeval_model)

        # ---- Combined score ----
        weights_sum = cfg.similarity_weight + cfg.lexical_weight
        combined = (cfg.similarity_weight * sim + cfg.lexical_weight * lex) / weights_sum

        if faithfulness is not None:
            total_w = weights_sum + cfg.faithfulness_weight
            combined = (
                cfg.similarity_weight * sim
                + cfg.lexical_weight * lex
                + cfg.faithfulness_weight * faithfulness
            ) / total_w

        status = _resolve_status(
            combined, cfg.verified_threshold, cfg.partial_threshold, issues
        )
        confidence = _confidence_from_score(combined)

        return ValidationResult(
            citation_id=citation.citation_id,
            claim_text=claim_text,
            evidence_text=evidence_text[:300],
            similarity=round(sim, 4),
            status=status,
            confidence=confidence,
            faithfulness_score=round(faithfulness, 4) if faithfulness is not None else None,
            issues=issues,
        )

    def validate_all(self, citations: list[Citation]) -> list[ValidationResult]:
        """Validate a batch of citations."""
        results = []
        for citation in citations:
            try:
                results.append(self.validate(citation))
            except Exception as exc:
                logger.error(
                    "Validation failed for citation '%s': %s",
                    citation.citation_id, exc,
                )
                results.append(ValidationResult(
                    citation_id=citation.citation_id,
                    claim_text=citation.claim.text,
                    evidence_text="",
                    similarity=citation.similarity,
                    status=CitationStatus.UNVERIFIED,
                    confidence=ConfidenceLevel.LOW,
                    issues=[f"Validation error: {exc}"],
                ))
        valid = sum(1 for r in results if r.is_valid)
        logger.info(
            "CitationValidator: %d/%d citations passed validation.",
            valid, len(results),
        )
        return results
