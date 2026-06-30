"""
Grounding Checker
=================
Sentence-level grounding verification: for each sentence in the answer,
determine whether it is supported by at least one retrieved context chunk.

Unlike the HallucinationDetector (which computes an aggregate score),
the GroundingChecker produces a per-sentence verdict that is useful for:
  • Highlighting ungrounded sentences in a UI
  • Selective re-retrieval for specific claims
  • Structured logging of which parts of the answer are risky
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import spacy as _spacy
    _SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SPACY_AVAILABLE = False

try:
    import nltk
    _NLTK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NLTK_AVAILABLE = False


# ------------------------------------------------------------------
# Data types
# ------------------------------------------------------------------

@dataclass
class SentenceVerdict:
    """Grounding verdict for one answer sentence."""
    sentence: str
    sentence_idx: int
    is_grounded: bool
    best_context_idx: Optional[int]     # index into contexts list (0-based)
    similarity: float                   # lexical overlap score [0, 1]
    token_overlap: float

    def to_dict(self) -> dict:
        return {
            "sentence_idx":    self.sentence_idx,
            "sentence":        self.sentence[:200],
            "is_grounded":     self.is_grounded,
            "best_context_idx": self.best_context_idx,
            "similarity":      round(self.similarity, 4),
            "token_overlap":   round(self.token_overlap, 4),
        }


@dataclass
class GroundingReport:
    """Complete grounding report for an answer."""
    answer: str
    total_sentences: int
    grounded_sentences: int
    ungrounded_sentences: int
    grounding_rate: float               # grounded / total
    verdicts: list[SentenceVerdict]

    @property
    def ungrounded_texts(self) -> list[str]:
        return [v.sentence for v in self.verdicts if not v.is_grounded]

    def to_dict(self) -> dict:
        return {
            "total_sentences":     self.total_sentences,
            "grounded_sentences":  self.grounded_sentences,
            "ungrounded_sentences": self.ungrounded_sentences,
            "grounding_rate":      round(self.grounding_rate, 4),
            "verdicts":            [v.to_dict() for v in self.verdicts],
        }


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class GroundingCheckerConfig:
    min_similarity: float = 0.35         # threshold for "grounded"
    spacy_model: str = "en_core_web_sm"
    use_embeddings: bool = False         # embed sentences for semantic similarity
    # Lexical blend weights
    token_weight: float = 0.5
    ngram_weight: float = 0.5


# ------------------------------------------------------------------
# Sentence splitting
# ------------------------------------------------------------------

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")
_SPACY_NLP: dict[str, Any] = {}


def _split_sentences(text: str, spacy_model: str) -> list[str]:
    if _SPACY_AVAILABLE:
        try:
            if spacy_model not in _SPACY_NLP:
                _SPACY_NLP[spacy_model] = _spacy.load(
                    spacy_model, disable=["ner", "textcat"]
                )
            doc = _SPACY_NLP[spacy_model](text)
            return [s.text.strip() for s in doc.sents if s.text.strip()]
        except Exception as exc:
            logger.debug("spaCy sentence split failed: %s", exc)
    if _NLTK_AVAILABLE:
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        from nltk.tokenize import sent_tokenize
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


# ------------------------------------------------------------------
# Similarity
# ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _token_set(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _token_overlap(sent: str, ctx: str) -> float:
    st = _token_set(sent)
    ct = _token_set(ctx)
    if not st:
        return 0.0
    return len(st & ct) / len(st)


def _ngram_recall(sent: str, ctx: str, n: int = 3) -> float:
    sw = sent.lower().split()
    cw = ctx.lower().split()
    if len(sw) < n:
        return 1.0 if sent.lower() in ctx.lower() else 0.0
    s_grams = {tuple(sw[i: i + n]) for i in range(len(sw) - n + 1)}
    c_grams = {tuple(cw[i: i + n]) for i in range(len(cw) - n + 1)}
    return len(s_grams & c_grams) / max(len(s_grams), 1)


def _best_context_score(
    sentence: str,
    contexts: list[str],
    tok_w: float,
    ng_w: float,
) -> tuple[float, int]:
    """Return (best_score, best_context_idx)."""
    best_score = 0.0
    best_idx   = -1
    for i, ctx in enumerate(contexts):
        tok = _token_overlap(sentence, ctx)
        ng  = _ngram_recall(sentence, ctx, n=3)
        score = (tok_w * tok + ng_w * ng) / (tok_w + ng_w)
        if score > best_score:
            best_score = score
            best_idx   = i
    return best_score, best_idx


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class GroundingChecker:
    """
    Verify sentence-level grounding of a generated answer against contexts.

    Parameters
    ----------
    config: :class:`GroundingCheckerConfig`
    embedder:
        Optional embedder (``embed_query(text) → list[float]``) for
        semantic similarity when ``config.use_embeddings=True``.
    """

    def __init__(
        self,
        config: Optional[GroundingCheckerConfig] = None,
        embedder: Optional[Any] = None,
    ) -> None:
        self.cfg = config or GroundingCheckerConfig()
        self.embedder = embedder

    # ------------------------------------------------------------------
    def check(self, answer: str, contexts: list[str]) -> GroundingReport:
        """
        Verify each sentence in *answer* against all *contexts*.

        Parameters
        ----------
        answer:   The generated answer string.
        contexts: Retrieved chunk texts used to produce the answer.

        Returns
        -------
        :class:`GroundingReport`
        """
        if not answer.strip():
            return GroundingReport(
                answer=answer, total_sentences=0, grounded_sentences=0,
                ungrounded_sentences=0, grounding_rate=0.0, verdicts=[],
            )

        sentences = _split_sentences(answer, self.cfg.spacy_model)
        verdicts  = []

        for idx, sent in enumerate(sentences):
            if len(sent.split()) < 3:
                # Skip very short fragments (e.g. "Yes." / "No.")
                continue

            score, ctx_idx = _best_context_score(
                sent, contexts, self.cfg.token_weight, self.cfg.ngram_weight
            )
            tok_overlap = _token_overlap(sent, contexts[ctx_idx]) if ctx_idx >= 0 else 0.0
            is_grounded = score >= self.cfg.min_similarity

            verdicts.append(SentenceVerdict(
                sentence=sent,
                sentence_idx=idx,
                is_grounded=is_grounded,
                best_context_idx=ctx_idx if ctx_idx >= 0 else None,
                similarity=round(score, 4),
                token_overlap=round(tok_overlap, 4),
            ))

        grounded   = sum(1 for v in verdicts if v.is_grounded)
        ungrounded = len(verdicts) - grounded
        rate = grounded / max(len(verdicts), 1)

        logger.info(
            "GroundingChecker: %d/%d sentences grounded (%.1f%%).",
            grounded, len(verdicts), rate * 100,
        )

        return GroundingReport(
            answer=answer,
            total_sentences=len(verdicts),
            grounded_sentences=grounded,
            ungrounded_sentences=ungrounded,
            grounding_rate=round(rate, 4),
            verdicts=verdicts,
        )
