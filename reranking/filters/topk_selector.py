"""
filters/topk_selector.py

Sorts scored chunks and selects the top-K most relevant ones.
"""

from __future__ import annotations

import logging

from reranking.schemas.rerank_result import ChunkInput, RerankResult
from reranking.scoring.relevance_scorer import ScoredChunk

logger = logging.getLogger(__name__)


class TopKSelector:
    """
    Selects the *k* highest-scoring chunks from a scored list.

    Design notes
    ------------
    * Ties are broken deterministically by ``chunk_id`` (lexicographic) so
      that results are reproducible across identical inputs.
    * The selector assigns 1-based ``rank`` values to all returned results,
      making downstream prompts easier to reason about.
    """

    def select(
        self,
        query: str,
        chunks: list[ChunkInput],
        scored: list[ScoredChunk],
        top_k: int,
    ) -> list[RerankResult]:
        """
        Sort scored chunks and return the top-*k* as :class:`RerankResult`.

        Args:
            query:   The original user query.
            chunks:  Original chunk objects (for text, source, metadata).
            scored:  Scored chunk objects produced by :class:`RelevanceScorer`.
            top_k:   Maximum number of results to return.

        Returns:
            Sorted list of :class:`RerankResult` with rank ∈ [1, top_k].

        Raises:
            ValueError: If *chunks* and *scored* differ in length or top_k < 1.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if len(chunks) != len(scored):
            raise ValueError(
                f"chunks ({len(chunks)}) and scored ({len(scored)}) must have "
                "the same length"
            )

        # Build a lookup for O(1) chunk access by id
        chunk_map: dict[str, ChunkInput] = {c.chunk_id: c for c in chunks}

        # Sort descending by combined score; tie-break by chunk_id ascending
        sorted_scored = sorted(
            scored,
            key=lambda s: (-s.combined_score, s.chunk_id),
        )

        top = sorted_scored[:top_k]

        results: list[RerankResult] = []
        for rank, sc in enumerate(top, start=1):
            chunk = chunk_map[sc.chunk_id]
            results.append(
                RerankResult(
                    query=query,
                    chunk_id=sc.chunk_id,
                    text=chunk.text,
                    retrieval_score=sc.retrieval_score,
                    rerank_score=sc.rerank_score_normalised,
                    rank=rank,
                    source=chunk.source,
                    metadata=chunk.metadata,
                )
            )

        logger.info(
            "TopKSelector: returning %d/%d chunks for query=%r",
            len(results),
            len(scored),
            query[:80],
        )
        return results
