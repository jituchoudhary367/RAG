"""
Core Orchestrator — wires all RAG phases together into a single query execution flow.

Flow:
  User Query
    → Cache Check
    → Query Processing (expansion, HyDE)
    → BM25 Sparse Retrieval
    → Dense Vector Retrieval
    → RRF Score Fusion
    → Cross-Encoder Reranking
    → Confidence Scoring
    → LLM Constrained Generation
    → Citation Mapping
    → Cache Store
    → Return Structured Response
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any

from config.logging import get_logger
from config.settings import get_settings
from core.exceptions import LowConfidenceError, QueryTooLongError
from config.constants import MAX_QUERY_LENGTH, CACHE_PREFIX_RESPONSE

logger = get_logger(__name__)
settings = get_settings()


class QueryRequest:
    def __init__(
        self,
        query: str,
        session_id: str | None = None,
        user_id: str | None = None,
        workspace: str = "default",
        top_k: int | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.query = query
        self.session_id = session_id or str(uuid.uuid4())
        self.user_id = user_id
        self.workspace = workspace
        self.top_k = top_k or settings.default_top_k
        self.confidence_threshold = confidence_threshold or settings.confidence_threshold
        self.trace_id = str(uuid.uuid4())


class QueryResponse:
    def __init__(
        self,
        answer: str,
        citations: list[dict],
        confidence: float,
        retrieval_results: list[dict],
        trace_id: str,
        latency_ms: float,
        decision: str = "answer",
    ) -> None:
        self.answer = answer
        self.citations = citations
        self.confidence = confidence
        self.retrieval_results = retrieval_results
        self.trace_id = trace_id
        self.latency_ms = latency_ms
        self.decision = decision

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "confidence": self.confidence,
            "retrieval_results": self.retrieval_results,
            "trace_id": self.trace_id,
            "latency_ms": self.latency_ms,
            "decision": self.decision,
        }


class RAGOrchestrator:
    """
    Central orchestrator that routes a query through the full RAG pipeline.
    Each component (retriever, reranker, generator, etc.) is injected via
    constructor to allow easy swapping and testing.
    """

    def __init__(
        self,
        retriever: Any = None,
        reranker: Any = None,
        confidence_engine: Any = None,
        generator: Any = None,
        citation_engine: Any = None,
        cache: Any = None,
        memory: Any = None,
        tracer: Any = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.confidence_engine = confidence_engine
        self.generator = generator
        self.citation_engine = citation_engine
        self.cache = cache
        self.memory = memory
        self.tracer = tracer

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute the full RAG pipeline for a user query."""
        start_time = time.perf_counter()
        logger.info(
            "rag_query_start",
            trace_id=request.trace_id,
            query_preview=request.query[:100],
            workspace=request.workspace,
        )

        # ── Validate query length ──────────────────────────────────────────────
        if len(request.query) > MAX_QUERY_LENGTH:
            raise QueryTooLongError(len(request.query), MAX_QUERY_LENGTH)

        # ── Cache lookup ───────────────────────────────────────────────────────
        cache_key = self._build_cache_key(request)
        if self.cache:
            cached = await self.cache.get(cache_key)
            if cached:
                logger.info("cache_hit", trace_id=request.trace_id)
                data = json.loads(cached)
                data["trace_id"] = request.trace_id
                elapsed = (time.perf_counter() - start_time) * 1000
                return QueryResponse(**data, latency_ms=elapsed)

        # ── Memory context ─────────────────────────────────────────────────────
        memory_context: str = ""
        if self.memory and request.user_id:
            memory_context = await self.memory.get_context(
                user_id=request.user_id, session_id=request.session_id
            )

        # ── Retrieval ──────────────────────────────────────────────────────────
        retrieval_results: list[dict] = []
        if self.retriever:
            retrieval_results = await self.retriever.retrieve(
                query=request.query,
                workspace=request.workspace,
                top_k=settings.reranker_top_n,
            )

        # ── Reranking ──────────────────────────────────────────────────────────
        if self.reranker and retrieval_results:
            retrieval_results = await self.reranker.rerank(
                query=request.query,
                candidates=retrieval_results,
                top_k=request.top_k,
            )

        # ── Confidence Scoring ─────────────────────────────────────────────────
        confidence_score = 0.0
        decision = "answer"
        if self.confidence_engine and retrieval_results:
            result = await self.confidence_engine.score(
                query=request.query,
                retrieved_chunks=retrieval_results,
            )
            confidence_score = result.get("confidence", 0.0)
            if confidence_score < request.confidence_threshold:
                decision = "refuse"

        # ── Generation ─────────────────────────────────────────────────────────
        answer = (
            "I couldn't find enough evidence in the provided documents to answer reliably."
        )
        citations: list[dict] = []

        if decision == "answer" and self.generator:
            gen_result = await self.generator.generate(
                query=request.query,
                context_chunks=retrieval_results[:request.top_k],
                memory_context=memory_context,
            )
            answer = gen_result.get("answer", answer)

            # ── Citation Mapping ───────────────────────────────────────────────
            if self.citation_engine:
                citations = await self.citation_engine.map_citations(
                    answer=answer,
                    chunks=retrieval_results[:request.top_k],
                )

        # ── Memory Update ──────────────────────────────────────────────────────
        if self.memory and request.user_id:
            await self.memory.update(
                user_id=request.user_id,
                session_id=request.session_id,
                query=request.query,
                answer=answer,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        response = QueryResponse(
            answer=answer,
            citations=citations,
            confidence=confidence_score,
            retrieval_results=retrieval_results[:request.top_k],
            trace_id=request.trace_id,
            latency_ms=round(elapsed_ms, 2),
            decision=decision,
        )

        # ── Cache Store ────────────────────────────────────────────────────────
        if self.cache and decision == "answer":
            payload = json.dumps({
                "answer": answer,
                "citations": citations,
                "confidence": confidence_score,
                "retrieval_results": retrieval_results[:request.top_k],
                "decision": decision,
            })
            await self.cache.set(cache_key, payload, ttl=settings.response_cache_ttl)

        logger.info(
            "rag_query_complete",
            trace_id=request.trace_id,
            confidence=confidence_score,
            decision=decision,
            latency_ms=elapsed_ms,
        )

        return response

    def _build_cache_key(self, request: QueryRequest) -> str:
        raw = f"{request.query}|{request.workspace}|{request.top_k}"
        return CACHE_PREFIX_RESPONSE + hashlib.sha256(raw.encode()).hexdigest()
