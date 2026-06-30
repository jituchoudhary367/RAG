"""
FastAPI dependency injection — provides shared services to route handlers.
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from core.orchestrator import RAGOrchestrator
from core.security import get_api_key


@lru_cache(maxsize=1)
def _build_orchestrator() -> RAGOrchestrator:
    """
    Build and cache the RAGOrchestrator singleton with all components wired.
    In production, each component is injected from their respective modules.
    """
    # Import lazily to avoid circular imports at module load time
    # Replace None with actual implementations as each module is ready
    return RAGOrchestrator(
        retriever=None,        # from retrieval.fusion.rank_merger import HybridRetriever
        reranker=None,         # from reranking.pipelines.rerank_pipeline import RerankPipeline
        confidence_engine=None,# from confidence.pipelines.confidence_pipeline import ConfidencePipeline
        generator=None,        # from generation.pipelines.generation_pipeline import GenerationPipeline
        citation_engine=None,  # from citations.pipelines.citation_pipeline import CitationPipeline
        cache=None,            # from caching.responses.llm_response_cache import LLMResponseCache
        memory=None,           # from memory.pipelines.memory_pipeline import MemoryPipeline
        tracer=None,           # from observability.tracing.langfuse_tracer import LangfuseTracer
    )


async def get_orchestrator() -> RAGOrchestrator:
    """FastAPI dependency that returns the RAGOrchestrator."""
    return _build_orchestrator()


async def require_api_key(api_key: str = Depends(get_api_key)) -> str:
    """FastAPI dependency that validates the API key and returns it."""
    return api_key
