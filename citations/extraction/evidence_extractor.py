"""
Evidence Extractor
==================
For each :class:`~citations.schemas.citation_result.Claim`, find the best
supporting evidence from the pool of retrieved chunks.

Matching strategies
-------------------
1. **Semantic similarity** – cosine similarity between the claim embedding
   and each chunk embedding (primary strategy).
2. **Lexical overlap**     – token F1 / Jaccard on the claim and chunk tokens
   (fast secondary signal; no embedder needed).
3. **LLM entailment**      – ask an LLM whether the chunk *entails* the claim
   (optional; highest quality, highest cost).

The extractor returns one :class:`~citations.schemas.citation_result.Evidence`
per claim (the best match above the minimum threshold), and optionally a ranked
list of alternatives.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NUMPY_AVAILABLE = False

from citations.schemas.citation_result import Claim, Evidence

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class EvidenceExtractorConfig:
    min_similarity: float = 0.45        # below this → no citation assigned
    top_k_candidates: int = 3           # alternatives to return per claim
    semantic_weight: float = 0.7        # blend weight (semantic vs lexical)
    lexical_weight: float = 0.3
    use_llm_entailment: bool = False
    # LLM entailment prompt template
    entailment_prompt: str = (
        "Does the following passage support the claim?\n\n"
        "Claim: {claim}\n\nPassage: {passage}\n\n"
        "Answer with a single word: Yes or No."
    )


# ------------------------------------------------------------------
# Cosine similarity helpers
# ------------------------------------------------------------------

def _cosine_numpy(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _cosine_pure(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def _cosine(a: list[float], b: list[float]) -> float:
    return _cosine_numpy(a, b) if _NUMPY_AVAILABLE else _cosine_pure(a, b)


# ------------------------------------------------------------------
# Lexical overlap
# ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenise(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _token_f1(claim_tokens: set[str], chunk_tokens: set[str]) -> float:
    if not claim_tokens or not chunk_tokens:
        return 0.0
    overlap = len(claim_tokens & chunk_tokens)
    precision = overlap / len(chunk_tokens)
    recall = overlap / len(claim_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _lexical_score(claim: str, chunk: str) -> float:
    ct = _tokenise(claim)
    ck = _tokenise(chunk)
    return (_token_f1(ct, ck) + _jaccard(ct, ck)) / 2.0


# ------------------------------------------------------------------
# LLM entailment
# ------------------------------------------------------------------

def _llm_entails(
    claim_text: str,
    chunk_text: str,
    llm_fn: Callable[[str], str],
    prompt_template: str,
) -> float:
    """Return 1.0 if LLM says 'yes', 0.0 for 'no', 0.5 on parse failure."""
    prompt = prompt_template.format(
        claim=claim_text,
        passage=chunk_text[:1500],
    )
    try:
        response = llm_fn(prompt).strip().lower()
        if response.startswith("yes"):
            return 1.0
        if response.startswith("no"):
            return 0.0
        return 0.5
    except Exception as exc:
        logger.warning("LLM entailment check failed: %s", exc)
        return 0.5


# ------------------------------------------------------------------
# Candidate scoring
# ------------------------------------------------------------------

@dataclass
class _ScoredCandidate:
    chunk_dict: dict[str, Any]
    semantic_score: float
    lexical_score: float
    combined: float


def _score_candidate(
    claim_text: str,
    claim_embedding: Optional[list[float]],
    chunk: dict[str, Any],
    sem_w: float,
    lex_w: float,
) -> _ScoredCandidate:
    chunk_text: str = chunk.get("text", "") or chunk.get("chunk_text", "")

    # Semantic score
    sem = 0.0
    chunk_vec = chunk.get("embedding") or chunk.get("vector")
    if claim_embedding and chunk_vec:
        sem = _cosine(claim_embedding, chunk_vec)

    # Lexical score
    lex = _lexical_score(claim_text, chunk_text)

    # Blend
    combined = (sem_w * sem + lex_w * lex) if claim_embedding else lex

    return _ScoredCandidate(
        chunk_dict=chunk,
        semantic_score=sem,
        lexical_score=lex,
        combined=combined,
    )


# ------------------------------------------------------------------
# Conversion helper
# ------------------------------------------------------------------

def _candidate_to_evidence(c: _ScoredCandidate) -> Evidence:
    chunk = c.chunk_dict
    text = chunk.get("text") or chunk.get("chunk_text", "")
    return Evidence(
        chunk_id=chunk.get("chunk_id", ""),
        doc_id=chunk.get("doc_id", ""),
        source=chunk.get("source") or chunk.get("parent_doc", ""),
        text=text,
        page_number=chunk.get("page_number") or chunk.get("page"),
        section=chunk.get("section", ""),
        similarity=round(c.combined, 4),
        token_count=chunk.get("token_count", len(text.split())),
        metadata={k: v for k, v in chunk.items()
                  if k not in {"text", "chunk_text", "embedding", "vector"}},
    )


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class EvidenceExtractor:
    """
    Match claims to their supporting evidence from a pool of retrieved chunks.

    Parameters
    ----------
    embedder:
        Optional object with ``.embed_query(text: str) → list[float]``.
        When supplied, semantic matching is available.
    llm_fn:
        Optional callable ``fn(prompt: str) → str`` for entailment checks.
    config:
        :class:`EvidenceExtractorConfig`.
    """

    def __init__(
        self,
        embedder: Optional[Any] = None,
        llm_fn: Optional[Callable[[str], str]] = None,
        config: Optional[EvidenceExtractorConfig] = None,
    ) -> None:
        self.embedder = embedder
        self.llm_fn = llm_fn
        self.cfg = config or EvidenceExtractorConfig()

    # ------------------------------------------------------------------
    def extract(
        self,
        claims: list[Claim],
        chunks: list[dict[str, Any]],
    ) -> dict[str, Optional[Evidence]]:
        """
        Map each claim to its best evidence.

        Parameters
        ----------
        claims: List of :class:`Claim` objects from the claim extractor.
        chunks: List of chunk dicts (from vector store search results or
                any retriever output).  Each dict must have at minimum:
                ``chunk_id``, ``doc_id``, ``text``/``chunk_text``.
                Optionally ``embedding``/``vector`` for semantic matching.

        Returns
        -------
        dict[claim_id → Evidence | None]
            None when no evidence exceeds ``min_similarity``.
        """
        if not claims:
            return {}
        if not chunks:
            logger.warning("No chunks provided to EvidenceExtractor.")
            return {c.claim_id: None for c in claims}

        # Pre-embed all claims in one batch if embedder is available
        claim_embeddings = self._embed_claims(claims)

        result: dict[str, Optional[Evidence]] = {}
        for claim in claims:
            emb = claim_embeddings.get(claim.claim_id)
            best = self._find_best(claim, emb, chunks)
            result[claim.claim_id] = best

        cited = sum(1 for v in result.values() if v is not None)
        logger.info(
            "EvidenceExtractor: %d/%d claims matched to evidence.",
            cited, len(claims),
        )
        return result

    def extract_with_alternatives(
        self,
        claims: list[Claim],
        chunks: list[dict[str, Any]],
    ) -> dict[str, list[Evidence]]:
        """
        Same as :meth:`extract` but returns top-K candidates per claim
        (including those below min_similarity, for debugging / reranking).
        """
        claim_embeddings = self._embed_claims(claims)
        result: dict[str, list[Evidence]] = {}
        for claim in claims:
            emb = claim_embeddings.get(claim.claim_id)
            candidates = self._rank_candidates(claim, emb, chunks)
            result[claim.claim_id] = [
                _candidate_to_evidence(c)
                for c in candidates[: self.cfg.top_k_candidates]
            ]
        return result

    # ------------------------------------------------------------------
    def _embed_claims(
        self, claims: list[Claim]
    ) -> dict[str, Optional[list[float]]]:
        """Return {claim_id: embedding} for all claims."""
        if not self.embedder:
            return {c.claim_id: None for c in claims}

        embeddings: dict[str, Optional[list[float]]] = {}
        for claim in claims:
            try:
                vec = self.embedder.embed_query(claim.text)
                embeddings[claim.claim_id] = vec
            except Exception as exc:
                logger.warning(
                    "Embedding failed for claim '%s': %s",
                    claim.claim_id, exc,
                )
                embeddings[claim.claim_id] = None
        return embeddings

    def _rank_candidates(
        self,
        claim: Claim,
        embedding: Optional[list[float]],
        chunks: list[dict[str, Any]],
    ) -> list[_ScoredCandidate]:
        cfg = self.cfg
        scored = [
            _score_candidate(
                claim.text, embedding, chunk, cfg.semantic_weight, cfg.lexical_weight
            )
            for chunk in chunks
        ]
        scored.sort(key=lambda c: c.combined, reverse=True)
        return scored

    def _find_best(
        self,
        claim: Claim,
        embedding: Optional[list[float]],
        chunks: list[dict[str, Any]],
    ) -> Optional[Evidence]:
        cfg = self.cfg
        ranked = self._rank_candidates(claim, embedding, chunks)
        if not ranked:
            return None

        best = ranked[0]
        if best.combined < cfg.min_similarity:
            logger.debug(
                "Claim '%s': best score %.3f below threshold %.3f.",
                claim.claim_id, best.combined, cfg.min_similarity,
            )
            return None

        # Optional LLM entailment check on the top candidate
        if cfg.use_llm_entailment and self.llm_fn:
            entail = _llm_entails(
                claim.text,
                best.chunk_dict.get("text") or best.chunk_dict.get("chunk_text", ""),
                self.llm_fn,
                cfg.entailment_prompt,
            )
            # Blend entailment into the score
            best = _ScoredCandidate(
                chunk_dict=best.chunk_dict,
                semantic_score=best.semantic_score,
                lexical_score=best.lexical_score,
                combined=round((best.combined + entail) / 2, 4),
            )
            if best.combined < cfg.min_similarity:
                return None

        return _candidate_to_evidence(best)
