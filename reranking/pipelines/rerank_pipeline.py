"""
pipelines/rerank_pipeline.py

End-to-end reranking pipeline: retrieved chunks → cross-encoder scoring
→ relevance fusion → top-K selection → LLM-ready context.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Union

from reranking.filters.topk_selector import TopKSelector
from reranking.models.bge_reranker import BGEReranker
from reranking.models.cohere_reranker import CohereReranker
from reranking.models.voyage_reranker import VoyageReranker
from reranking.schemas.rerank_result import (
    RerankerRequest,
    RerankerResponse,
    RerankerType,
)
from reranking.scoring.relevance_scorer import RelevanceScorer
from reranking.scoring.score_normalizer import NormalisationStrategy

logger = logging.getLogger(__name__)

_AnyReranker = Union[BGEReranker, CohereReranker, VoyageReranker]


class RerankPipeline:
    """
    Orchestrates the full reranking stage of a RAG pipeline.

    Pipeline stages
    ---------------
    1. Receive *N* retrieved chunks (typically ≤ 100).
    2. Pass (query, chunk_text) pairs to the selected cross-encoder.
    3. Normalise raw cross-encoder scores.
    4. Fuse retrieval and rerank scores via :class:`RelevanceScorer`.
    5. Select the top-*k* chunks via :class:`TopKSelector`.
    6. Return a :class:`RerankerResponse` ready for the generation layer.

    Args:
        reranker:           A pre-configured reranker instance, or ``None``
                            to use the default :class:`BGEReranker`.
        retrieval_weight:   Weight for retrieval score in final fusion (0–1).
                            Default 0.0 means the reranker score drives rank.
        norm_strategy:      Score normalisation method.
    """

    def __init__(
        self,
        reranker: Optional[_AnyReranker] = None,
        retrieval_weight: float = 0.0,
        norm_strategy: NormalisationStrategy = NormalisationStrategy.MIN_MAX,
    ) -> None:
        self._reranker: Optional[_AnyReranker] = reranker
        self._scorer = RelevanceScorer(
            retrieval_weight=retrieval_weight,
            norm_strategy=norm_strategy,
        )
        self._selector = TopKSelector()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        reranker_type: RerankerType = RerankerType.BGE,
        retrieval_weight: float = 0.0,
        norm_strategy: NormalisationStrategy = NormalisationStrategy.MIN_MAX,
        **reranker_kwargs,
    ) -> "RerankPipeline":
        """
        Construct a pipeline with the specified reranker backend.

        Args:
            reranker_type:   Which backend to use.
            retrieval_weight: Score fusion weight for retrieval scores.
            norm_strategy:   Normalisation strategy.
            **reranker_kwargs: Forwarded to the reranker constructor.

        Returns:
            Fully configured :class:`RerankPipeline`.
        """
        reranker: _AnyReranker
        if reranker_type == RerankerType.BGE:
            reranker = BGEReranker(**reranker_kwargs)
        elif reranker_type == RerankerType.COHERE:
            reranker = CohereReranker(**reranker_kwargs)
        elif reranker_type == RerankerType.VOYAGE:
            reranker = VoyageReranker(**reranker_kwargs)
        else:
            raise ValueError(f"Unsupported reranker type: {reranker_type!r}")

        return cls(
            reranker=reranker,
            retrieval_weight=retrieval_weight,
            norm_strategy=norm_strategy,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, request: RerankerRequest) -> RerankerResponse:
        """
        Execute the reranking pipeline for a single query.

        Args:
            request: Validated :class:`RerankerRequest`.

        Returns:
            :class:`RerankerResponse` with top-*k* results sorted by rank.

        Raises:
            RuntimeError: If the underlying reranker fails.
        """
        t0 = time.perf_counter()
        reranker = self._resolve_reranker(request.reranker)

        passages = [chunk.text for chunk in request.chunks]

        logger.info(
            "RerankPipeline.run | query=%r chunks=%d top_k=%d backend=%s",
            request.query[:80],
            len(request.chunks),
            request.top_k,
            request.reranker,
        )

        # Step 1 — Cross-encoder scoring
        raw_scores = reranker.score(request.query, passages)

        # Step 2 — Relevance fusion
        chunk_ids = [c.chunk_id for c in request.chunks]
        retrieval_scores = [c.retrieval_score for c in request.chunks]
        scored_chunks = self._scorer.score(chunk_ids, retrieval_scores, raw_scores)

        # Step 3 — Top-K selection
        results = self._selector.select(
            query=request.query,
            chunks=request.chunks,
            scored=scored_chunks,
            top_k=request.top_k,
        )

        elapsed = time.perf_counter() - t0
        logger.info(
            "RerankPipeline.run complete | returned=%d elapsed=%.3fs",
            len(results),
            elapsed,
        )

        return RerankerResponse(
            query=request.query,
            results=results,
            reranker_used=request.reranker,
            total_chunks_received=len(request.chunks),
            total_chunks_returned=len(results),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_reranker(self, reranker_type: RerankerType) -> _AnyReranker:
        """
        Return the pipeline's pre-configured reranker if available,
        otherwise instantiate a default for the requested type.
        """
        if self._reranker is not None:
            return self._reranker

        logger.debug("No pre-configured reranker; building default for %s", reranker_type)
        if reranker_type == RerankerType.BGE:
            self._reranker = BGEReranker()
        elif reranker_type == RerankerType.COHERE:
            self._reranker = CohereReranker()
        elif reranker_type == RerankerType.VOYAGE:
            self._reranker = VoyageReranker()
        else:
            raise ValueError(f"Unsupported reranker type: {reranker_type!r}")

        return self._reranker
