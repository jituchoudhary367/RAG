"""
Evidence Checker
================
Second-pass validation layer that detects:

  1. **Hallucinations** – claims that contradict their cited evidence.
  2. **Numeric mismatches** – numbers in the claim not present in the evidence.
  3. **Entity mismatches** – named entities (dates, names, quantities) that
     appear in the claim but not in the evidence.
  4. **Unsupported superlatives** – absolute statements ("always", "never",
     "all employees") not backed by the evidence.
  5. **Cross-citation conflicts** – two citations that make contradictory
     statements about the same fact.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from citations.schemas.citation_result import (
    Citation,
    CitationStatus,
    ValidationResult,
)

logger = logging.getLogger(__name__)

try:
    import spacy as _spacy
    _SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SPACY_AVAILABLE = False

# ------------------------------------------------------------------
# Patterns
# ------------------------------------------------------------------

_RE_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s*%|days?|hours?|weeks?|months?|years?)?\b")
_RE_DATE   = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2},?\s*\d{4})\b",
    re.IGNORECASE,
)
_RE_SUPERLATIVE = re.compile(
    r"\b(always|never|all|every|no one|nobody|everyone|entirely|"
    r"completely|absolutely|must|mandatory|required|prohibited)\b",
    re.IGNORECASE,
)
_RE_NEGATION = re.compile(r"\b(not|no|never|cannot|can't|isn't|aren't|won't|"
                           r"doesn't|don't|didn't|prohibited|disallowed)\b", re.IGNORECASE)


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class EvidenceCheckerConfig:
    check_numeric_mismatch: bool = True
    check_entity_mismatch: bool = True
    check_superlatives: bool = True
    check_negation_conflict: bool = True
    check_cross_citation_conflict: bool = True
    spacy_model: str = "en_core_web_sm"
    # Fraction of claim numbers that must appear in evidence
    numeric_coverage_threshold: float = 0.5


# ------------------------------------------------------------------
# Numeric mismatch
# ------------------------------------------------------------------

def _extract_numbers(text: str) -> set[str]:
    return {m.group().lower().replace(",", "") for m in _RE_NUMBER.finditer(text)}


def _check_numeric(claim: str, evidence: str) -> list[str]:
    claim_nums = _extract_numbers(claim)
    if not claim_nums:
        return []
    evid_nums = _extract_numbers(evidence)
    missing = claim_nums - evid_nums
    if not missing:
        return []
    return [
        f"Numeric value(s) in claim not found in evidence: {', '.join(sorted(missing))}"
    ]


# ------------------------------------------------------------------
# Entity mismatch (spaCy NER or regex dates)
# ------------------------------------------------------------------

_SPACY_NLP: dict[str, object] = {}


def _get_spacy(model: str):
    if model not in _SPACY_NLP:
        _SPACY_NLP[model] = _spacy.load(model)
    return _SPACY_NLP[model]


def _extract_entities_spacy(text: str, model: str) -> set[str]:
    nlp = _get_spacy(model)
    doc = nlp(text)
    return {ent.text.lower().strip() for ent in doc.ents
            if ent.label_ in {"DATE", "TIME", "CARDINAL", "PERCENT",
                               "MONEY", "QUANTITY", "ORG", "PERSON", "GPE"}}


def _extract_entities_regex(text: str) -> set[str]:
    return {m.group().lower().strip() for m in _RE_DATE.finditer(text)}


def _check_entities(
    claim: str, evidence: str, use_spacy: bool, spacy_model: str
) -> list[str]:
    if use_spacy and _SPACY_AVAILABLE:
        try:
            claim_ents  = _extract_entities_spacy(claim, spacy_model)
            evid_ents   = _extract_entities_spacy(evidence, spacy_model)
        except Exception:
            claim_ents = _extract_entities_regex(claim)
            evid_ents  = _extract_entities_regex(evidence)
    else:
        claim_ents = _extract_entities_regex(claim)
        evid_ents  = _extract_entities_regex(evidence)

    missing = claim_ents - evid_ents
    if not missing:
        return []
    return [
        f"Entity/date in claim not found in evidence: {', '.join(sorted(missing)[:5])}"
    ]


# ------------------------------------------------------------------
# Superlative check
# ------------------------------------------------------------------

def _check_superlatives(claim: str, evidence: str) -> list[str]:
    claim_supers = set(m.group().lower() for m in _RE_SUPERLATIVE.finditer(claim))
    evid_supers  = set(m.group().lower() for m in _RE_SUPERLATIVE.finditer(evidence))
    unsupported = claim_supers - evid_supers
    if not unsupported:
        return []
    return [
        f"Absolute/superlative term(s) in claim not substantiated by evidence: "
        f"{', '.join(sorted(unsupported))}"
    ]


# ------------------------------------------------------------------
# Negation conflict
# ------------------------------------------------------------------

def _has_negation(text: str) -> bool:
    return bool(_RE_NEGATION.search(text))


def _check_negation(claim: str, evidence: str) -> list[str]:
    claim_neg = _has_negation(claim)
    evid_neg  = _has_negation(evidence)
    if claim_neg != evid_neg:
        return [
            "Potential negation conflict: claim and evidence have opposite polarity."
        ]
    return []


# ------------------------------------------------------------------
# Cross-citation conflict
# ------------------------------------------------------------------

def _claims_conflict(c1: str, c2: str) -> bool:
    """
    Heuristic: same subject, opposite negation polarity → potential conflict.
    Not a substitute for LLM-level NLI but catches obvious contradictions.
    """
    n1 = _has_negation(c1)
    n2 = _has_negation(c2)
    if n1 == n2:
        return False
    # Check for shared content words
    t1 = set(re.findall(r"[a-z]{4,}", c1.lower()))
    t2 = set(re.findall(r"[a-z]{4,}", c2.lower()))
    overlap = len(t1 & t2)
    return overlap >= 3   # share at least 3 meaningful words


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class EvidenceChecker:
    """
    Perform deep evidence quality checks on validated citations.

    Parameters
    ----------
    config: :class:`EvidenceCheckerConfig`
    """

    def __init__(self, config: Optional[EvidenceCheckerConfig] = None) -> None:
        self.cfg = config or EvidenceCheckerConfig()

    # ------------------------------------------------------------------
    def check(self, citation: Citation) -> list[str]:
        """
        Run all configured checks on a single citation.

        Returns
        -------
        list[str]
            List of issue descriptions (empty if no issues found).
        """
        cfg = self.cfg
        claim_text = citation.claim.text
        evid_text  = citation.evidence.text
        issues: list[str] = []

        if cfg.check_numeric_mismatch:
            issues.extend(_check_numeric(claim_text, evid_text))

        if cfg.check_entity_mismatch:
            issues.extend(
                _check_entities(
                    claim_text, evid_text,
                    use_spacy=_SPACY_AVAILABLE,
                    spacy_model=cfg.spacy_model,
                )
            )

        if cfg.check_superlatives:
            issues.extend(_check_superlatives(claim_text, evid_text))

        if cfg.check_negation_conflict:
            issues.extend(_check_negation(claim_text, evid_text))

        return issues

    # ------------------------------------------------------------------
    def check_all(
        self,
        citations: list[Citation],
        validation_results: list[ValidationResult],
    ) -> list[ValidationResult]:
        """
        Append issues from deep checks into existing ValidationResult objects.
        Also runs cross-citation conflict detection across all citations.

        Returns the (mutated) validation_results list.
        """
        # Per-citation checks
        vr_by_id = {vr.citation_id: vr for vr in validation_results}
        for citation in citations:
            issues = self.check(citation)
            vr = vr_by_id.get(citation.citation_id)
            if vr and issues:
                vr.issues.extend(issues)
                # Downgrade status if new issues detected
                if vr.status == CitationStatus.VERIFIED and issues:
                    vr.status = CitationStatus.PARTIAL

        # Cross-citation conflict detection
        if self.cfg.check_cross_citation_conflict and len(citations) > 1:
            self._detect_cross_conflicts(citations, vr_by_id)

        flagged = sum(1 for vr in validation_results if vr.issues)
        logger.info(
            "EvidenceChecker: %d/%d citations flagged with issues.",
            flagged, len(validation_results),
        )
        return validation_results

    # ------------------------------------------------------------------
    def _detect_cross_conflicts(
        self,
        citations: list[Citation],
        vr_map: dict[str, ValidationResult],
    ) -> None:
        claim_texts = [(c.citation_id, c.claim.text) for c in citations]
        for i in range(len(claim_texts)):
            for j in range(i + 1, len(claim_texts)):
                id_a, text_a = claim_texts[i]
                id_b, text_b = claim_texts[j]
                if _claims_conflict(text_a, text_b):
                    msg = (
                        f"Potential conflict with citation {id_b}: "
                        f"'{text_b[:80]}…'"
                    )
                    vr_a = vr_map.get(id_a)
                    if vr_a:
                        vr_a.issues.append(msg)
                        if vr_a.status == CitationStatus.VERIFIED:
                            vr_a.status = CitationStatus.PARTIAL
                    logger.debug("Cross-citation conflict: %s ↔ %s", id_a, id_b)
