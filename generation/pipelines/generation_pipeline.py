"""
generation_pipeline.py
----------------------
End-to-end constrained generation pipeline.

Orchestrates the full flow::

    Validated context
          ↓
    Constrained prompt (SystemPromptBuilder + AnswerPromptBuilder)
          ↓
    LLM generation with retry (ResponseGenerator)
          ↓
    Output parsing + validation (PydanticOutputParser + OutputValidator)
          ↓
    Citation mapping (CitationBuilder + SourceMapper)
          ↓
    Confidence scoring
          ↓
    Structured AnswerResponse

Quick-start
-----------
    from generation.pipelines.generation_pipeline import (
        GenerationPipeline, PipelineConfig
    )
    from generation.models.llm_factory import LLMFactory

    llm = LLMFactory.create("anthropic")
    pipeline = GenerationPipeline(llm=llm)
    response = pipeline.run(query="What is the refund policy?", chunks=chunks)
    print(response.answer)
    print(response.citations)
"""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from generation.citations.citation_builder import CitationBuilder
from generation.citations.source_mapper import SourceMapper
from generation.models.llm_factory import BaseLLM, LLMFactory
from generation.models.response_generator import ResponseGenerator
from generation.parsers.output_validator import OutputValidator, ValidationConfig
from generation.prompts.answer_prompt import AnswerPromptBuilder
from generation.prompts.refusal_prompt import build_refusal_response
from generation.prompts.system_prompt import SystemPromptBuilder
from generation.schemas.answer_response import AnswerResponse, GenerationStatus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Centralised configuration for the generation pipeline."""

    # LLM
    provider: str = "anthropic"
    model: Optional[str] = None          # None = provider default
    temperature: float = 0.0
    max_tokens: int = 1024

    # Retry
    max_retries: int = 2

    # Prompt
    persona_addendum: Optional[str] = None
    max_context_chars: int = 12_000
    extra_instructions: Optional[str] = None

    # Validation
    require_citations: bool = True
    min_answer_chars: int = 10
    allow_hallucination_markers: bool = False

    # Citation
    snippet_chars: int = 280

    # Source registry (doc_id → metadata)
    source_registry: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class GenerationPipeline:
    """
    Fully wired constrained generation pipeline.

    Parameters
    ----------
    llm:
        Pre-built :class:`BaseLLM` backend.  When ``None``, the pipeline
        instantiates one from ``config.provider``.
    config:
        Optional :class:`PipelineConfig`.
    """

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self._cfg = config or PipelineConfig()

        # LLM
        if llm is not None:
            self._llm = llm
        else:
            factory_kwargs: Dict[str, Any] = {}
            if self._cfg.model:
                factory_kwargs["model"] = self._cfg.model
            self._llm = LLMFactory.create(self._cfg.provider, **factory_kwargs)

        # Sub-components
        self._sys_builder = SystemPromptBuilder(
            persona_addendum=self._cfg.persona_addendum
        )
        self._ans_builder = AnswerPromptBuilder(
            max_context_chars=self._cfg.max_context_chars
        )
        self._validator = OutputValidator(
            ValidationConfig(
                min_answer_chars=self._cfg.min_answer_chars,
                require_citations=self._cfg.require_citations,
                allow_hallucination_markers=self._cfg.allow_hallucination_markers,
            )
        )
        self._generator = ResponseGenerator(
            llm=self._llm,
            system_prompt_builder=self._sys_builder,
            answer_prompt_builder=self._ans_builder,
            validator=self._validator,
            max_retries=self._cfg.max_retries,
            temperature=self._cfg.temperature,
            max_tokens=self._cfg.max_tokens,
        )
        self._citation_builder = CitationBuilder(
            snippet_chars=self._cfg.snippet_chars
        )
        self._source_mapper = SourceMapper(registry=self._cfg.source_registry)

        logger.info(
            "GenerationPipeline ready (provider=%s, model=%s).",
            self._cfg.provider,
            self._llm.model_id,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> AnswerResponse:
        """
        Execute the full constrained generation pipeline.

        Parameters
        ----------
        query:
            The user's question.
        chunks:
            Retrieved context chunks.  Each dict must contain
            ``chunk_id``, ``doc_id``, ``text``, and optionally
            ``source``, ``final_score``, ``metadata``.

        Returns
        -------
        AnswerResponse
            Fully structured, validated, and citation-enriched response.
        """
        if not query.strip():
            raise ValueError("Query must not be empty.")

        t_start = time.perf_counter()

        # 1. Guard: empty context
        if not chunks:
            return build_refusal_response(
                reason="No context provided to the generation pipeline.",
                model_id=self._llm.model_id,
            )

        # 2. Generate (with retry/repair)
        raw_output, response = self._generator.generate(
            query=query, context_chunks=chunks
        )

        # 3. Enrich citations when generation succeeded
        if raw_output is not None and response.status == GenerationStatus.SUCCESS:
            citations = self._citation_builder.build(raw_output, chunks)
            citations = self._source_mapper.enrich(citations)
            response.citations = citations
            response.confidence = self._compute_confidence(citations, chunks)

        # 4. Annotate total latency
        response.latency_ms = (time.perf_counter() - t_start) * 1000

        logger.info(
            "Pipeline: status=%s  citations=%d  latency=%.1fms  query=%r",
            response.status,
            len(response.citations),
            response.latency_ms,
            query,
        )
        return response

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_confidence(
        citations: list,
        chunks: List[Dict[str, Any]],
    ) -> Optional[float]:
        """
        Aggregate the final_score of cited chunks into a single confidence
        value.  Returns None if no scores are present.
        """
        chunk_scores = {c["chunk_id"]: c.get("final_score") for c in chunks}
        cited_scores = [
            chunk_scores.get(c.chunk_id)
            for c in citations
            if chunk_scores.get(c.chunk_id) is not None
        ]
        if not cited_scores:
            return None
        return round(statistics.mean(cited_scores), 4)
