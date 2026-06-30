"""
pipeline.py
-----------
Hybrid retrieval pipeline orchestrator.

Wires together query processing, BM25 sparse retrieval, Qdrant dense
retrieval, score fusion (RRF or weighted), and optional reranking into a
single callable entry-point.

Quick-start
-----------
    from retrieval.pipeline import HybridRetrievalPipeline, PipelineConfig
    from retrieval.dense.vector_retriever import SentenceTransformerEmbedder, VectorRetriever

    embedder = SentenceTransformerEmbedder()
    vector_retriever = VectorRetriever("my_collection", embedder)

    pipeline = HybridRetrievalPipeline(
        corpus=corpus_dicts,
        vector_retriever=vector_retriever,
    )
    response = pipeline.run("What is the refund policy?", top_k=5)
    print(response.context_text)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from retrieval.dense.vector_retriever import VectorRetriever
from retrieval.fusion.rank_merger import FusionMethod, RankMerger
from retrieval.query.query_expansion import BaseQueryExpander
from retrieval.query.query_processor import QueryProcessor
from retrieval.reranking.candidate_selector import CandidateSelector
from retrieval.schemas.retrieval_result import RetrievalResponse, RetrievalResult
from retrieval.sparse.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Centralised configuration for the hybrid pipeline."""

    # Retrieval breadth before fusion
    bm25_top_k: int = 20
    vector_top_k: int = 20

    # Fusion
    fusion_method: FusionMethod = "rrf"
    rrf_k: int = 60
    weighted_alpha: float = 0.5

    # Final selection
    final_top_k: int = 5
    score_threshold: float = 0.0

    # Cross-encoder reranking (optional)
    cross_encoder_model: Optional[str] = None

    # BM25 variant
    bm25_variant: str = "okapi"

    # Query processing
    remove_stopwords: bool = False
    query_expander: Optional[BaseQueryExpander] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class HybridRetrievalPipeline:
    """
    End-to-end hybrid retrieval pipeline.

    Parameters
    ----------
    corpus:
        List of chunk dicts for BM25 (keys: chunk_id, doc_id, text, source).
    vector_retriever:
        Initialised VectorRetriever.
    config:
        Optional PipelineConfig; sensible defaults are used when not supplied.
    """

    def __init__(
        self,
        corpus: List[Dict[str, Any]],
        vector_retriever: VectorRetriever,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self._cfg = config or PipelineConfig()
        self._processor = QueryProcessor(remove_stopwords=self._cfg.remove_stopwords)
        self._bm25 = BM25Retriever(corpus, variant=self._cfg.bm25_variant)
        self._vector = vector_retriever
        self._merger = RankMerger(
            method=self._cfg.fusion_method,
            top_k=max(self._cfg.bm25_top_k, self._cfg.vector_top_k),
            rrf_k=self._cfg.rrf_k,
            alpha=self._cfg.weighted_alpha,
        )
        self._selector = CandidateSelector(
            top_k=self._cfg.final_top_k,
            score_threshold=self._cfg.score_threshold,
            cross_encoder_model=self._cfg.cross_encoder_model,
        )
        self._expander = self._cfg.query_expander
        logger.info("HybridRetrievalPipeline ready (fusion=%s).", self._cfg.fusion_method)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, raw_query: str, top_k: Optional[int] = None) -> RetrievalResponse:
        """
        Execute the full hybrid retrieval pipeline.

        Parameters
        ----------
        raw_query:
            User-supplied query string.
        top_k:
            Override the config-level final_top_k for this call.

        Returns
        -------
        RetrievalResponse
            Contains ranked results and the aggregated context text.
        """
        effective_top_k = top_k or self._cfg.final_top_k

        # 1. Process query
        processed = self._processor.process(raw_query)
        if self._expander is not None:
            processed = self._expander.expand(processed)

        # 2. Sparse retrieval (BM25)
        bm25_results: List[RetrievalResult] = self._bm25.retrieve(
            processed, top_k=self._cfg.bm25_top_k
        )

        # 3. Dense retrieval (vector)
        vector_results: List[RetrievalResult] = self._vector.retrieve(
            processed, top_k=self._cfg.vector_top_k
        )

        # 4. Fusion
        fused = self._merger.merge(bm25_results, vector_results)

        # 5. Selection / reranking
        self._selector.top_k = effective_top_k
        final = self._selector.select(fused, query=processed.normalised)

        logger.info(
            "Pipeline: bm25=%d  vector=%d  fused=%d  final=%d  query=%r",
            len(bm25_results),
            len(vector_results),
            len(fused),
            len(final),
            processed.normalised,
        )

        return RetrievalResponse(
            query=processed,
            results=final,
            total_candidates=len(fused),
            top_k=effective_top_k,
            fusion_method=self._cfg.fusion_method,
        )
