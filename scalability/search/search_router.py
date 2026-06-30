"""
search/search_router.py

Hybrid search router: fans out queries to Qdrant (dense) and
OpenSearch (sparse/BM25) concurrently, then fuses results with
Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from dataclasses import dataclass
from typing import Any, Optional

from scalability.retrieval.qdrant_cluster import QdrantClusterClient
from scalability.search.opensearch_cluster import OpenSearchClusterClient

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 10.0
_RRF_K = 60                  # RRF constant — standard value from the paper


@dataclass
class SearchResult:
    doc_id: str
    text: str
    score: float
    source: Optional[str] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    metadata: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}


class SearchRouter:
    """
    Concurrent hybrid search with RRF score fusion.

    Both retrievers are queried in parallel using a thread pool.
    Individual failures are logged and treated as empty results so a
    partial outage degrades gracefully rather than failing the request.

    Args:
        qdrant_client:        Connected Qdrant cluster client.
        opensearch_client:    Connected OpenSearch cluster client.
        qdrant_collection:    Default collection name for dense search.
        opensearch_index:     Default index name for BM25 search.
        timeout_s:            Per-retriever wall-clock timeout.
        rrf_k:                RRF smoothing constant (default 60).
    """

    def __init__(
        self,
        qdrant_client: QdrantClusterClient,
        opensearch_client: OpenSearchClusterClient,
        qdrant_collection: str,
        opensearch_index: str,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        rrf_k: int = _RRF_K,
    ) -> None:
        self.qdrant = qdrant_client
        self.opensearch = opensearch_client
        self.qdrant_collection = qdrant_collection
        self.opensearch_index = opensearch_index
        self.timeout_s = timeout_s
        self.rrf_k = rrf_k
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="search_router")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query_text: str,
        query_vector: list[float],
        dense_top_k: int = 50,
        sparse_top_k: int = 50,
        final_top_k: int = 20,
        opensearch_fields: Optional[list[str]] = None,
    ) -> list[SearchResult]:
        """
        Execute hybrid search and return RRF-fused results.

        Args:
            query_text:        Raw text query for BM25 search.
            query_vector:      Query embedding for dense search.
            dense_top_k:       Candidates from Qdrant.
            sparse_top_k:      Candidates from OpenSearch.
            final_top_k:       Final result count after fusion.
            opensearch_fields: Fields to search in OpenSearch (multi-match).

        Returns:
            List of :class:`SearchResult` sorted by RRF score descending.
        """
        dense_future = self._executor.submit(
            self._dense_search, query_vector, dense_top_k
        )
        sparse_future = self._executor.submit(
            self._sparse_search, query_text, sparse_top_k, opensearch_fields or ["text"]
        )

        dense_results: list[SearchResult] = []
        sparse_results: list[SearchResult] = []

        for future in as_completed(
            {dense_future: "dense", sparse_future: "sparse"},
            timeout=self.timeout_s,
        ):
            label = {dense_future: "dense", sparse_future: "sparse"}[future]
            try:
                result = future.result(timeout=0)
                if label == "dense":
                    dense_results = result
                else:
                    sparse_results = result
            except TimeoutError:
                logger.error("%s search timed out after %.1fs", label, self.timeout_s)
            except Exception as exc:
                logger.error("%s search failed: %s", label, exc)

        fused = self._rrf_fuse(dense_results, sparse_results, final_top_k)
        logger.info(
            "SearchRouter: dense=%d sparse=%d → fused=%d (top_k=%d)",
            len(dense_results), len(sparse_results), len(fused), final_top_k,
        )
        return fused

    def close(self) -> None:
        self._executor.shutdown(wait=False)

    # ------------------------------------------------------------------
    # Internal retrieval
    # ------------------------------------------------------------------

    def _dense_search(
        self, query_vector: list[float], top_k: int
    ) -> list[SearchResult]:
        hits = self.qdrant.search(
            collection_name=self.qdrant_collection,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )
        results = []
        for i, hit in enumerate(hits):
            payload = hit.payload or {}
            results.append(
                SearchResult(
                    doc_id=str(hit.id),
                    text=payload.get("text", ""),
                    score=hit.score,
                    source=payload.get("source"),
                    dense_rank=i + 1,
                    metadata=payload,
                )
            )
        return results

    def _sparse_search(
        self,
        query_text: str,
        top_k: int,
        fields: list[str],
    ) -> list[SearchResult]:
        query = {
            "multi_match": {
                "query": query_text,
                "fields": fields,
                "type": "best_fields",
            }
        }
        hits = self.opensearch.search(
            index_name=self.opensearch_index,
            query=query,
            size=top_k,
        )
        results = []
        for i, hit in enumerate(hits):
            results.append(
                SearchResult(
                    doc_id=hit.get("_id", ""),
                    text=hit.get("text", ""),
                    score=hit.get("_score", 0.0),
                    source=hit.get("source"),
                    sparse_rank=i + 1,
                    metadata=hit,
                )
            )
        return results

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _rrf_fuse(
        self,
        dense: list[SearchResult],
        sparse: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """
        Reciprocal Rank Fusion: score_i = Σ 1/(k + rank_j) over all lists j.
        """
        rrf_scores: dict[str, float] = {}
        result_map: dict[str, SearchResult] = {}

        for rank, res in enumerate(dense, start=1):
            rrf_scores[res.doc_id] = rrf_scores.get(res.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
            if res.doc_id not in result_map:
                result_map[res.doc_id] = res
            else:
                result_map[res.doc_id].metadata.update({"dense_rank": rank})

        for rank, res in enumerate(sparse, start=1):
            rrf_scores[res.doc_id] = rrf_scores.get(res.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
            if res.doc_id not in result_map:
                result_map[res.doc_id] = res
            else:
                result_map[res.doc_id].metadata.update({"sparse_rank": rank})

        sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]
        fused: list[SearchResult] = []
        for doc_id in sorted_ids:
            res = result_map[doc_id]
            fused.append(
                SearchResult(
                    doc_id=res.doc_id,
                    text=res.text,
                    score=rrf_scores[doc_id],
                    source=res.source,
                    dense_rank=res.dense_rank,
                    sparse_rank=res.sparse_rank,
                    metadata=res.metadata,
                )
            )
        return fused
