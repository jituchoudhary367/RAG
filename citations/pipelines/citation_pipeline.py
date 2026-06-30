"""
Citation Pipeline
=================
Orchestrates the complete citation flow:

  Generated Answer
    → Claim Extraction        (ClaimExtractor)
    → Evidence Matching       (EvidenceExtractor)
    → Chunk Mapping           (ChunkMapper)
    → Source Enrichment       (SourceMapper)
    → Page Resolution         (PageMapper)
    → Citation Validation     (CitationValidator)
    → Evidence Checking       (EvidenceChecker)
    → Inline Marker Insertion (InlineCitationFormatter)
    → Bibliography Building   (ReferenceBuilder)
    → CitationResult

Every stage is individually configurable and can be replaced with a
custom implementation as long as it honours the shared schema types.

Usage
-----
::

    pipeline = CitationPipeline.from_config(
        CitationPipelineConfig(
            embedder=my_embedder,
            llm_fn=my_llm,
            pdf_base_dir="/data/docs",
        )
    )
    result = pipeline.run(answer=llm_answer, chunks=retrieved_chunks)
    print(result.cited_answer)
    print(result.to_dict())
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

from citations.extraction.claim_extractor import ClaimExtractor
from citations.extraction.evidence_extractor import (
    EvidenceExtractor,
    EvidenceExtractorConfig,
)
from citations.formatting.inline_citations import (
    InlineCitationConfig,
    InlineCitationFormatter,
    MarkerFormat,
)
from citations.formatting.reference_builder import (
    BibFormat,
    ReferenceBuilder,
    ReferenceBuilderConfig,
)
from citations.mapping.chunk_mapper import ChunkMapper, ChunkMapperConfig
from citations.mapping.page_mapper import PageMapper
from citations.mapping.source_mapper import SourceMapper, SourceRegistry
from citations.schemas.citation_result import (
    Citation,
    CitationResult,
    CitationStatus,
    Claim,
)
from citations.validation.citation_validator import (
    CitationValidator,
    CitationValidatorConfig,
)
from citations.validation.evidence_checker import EvidenceChecker, EvidenceCheckerConfig


# ------------------------------------------------------------------
# Pipeline config
# ------------------------------------------------------------------

@dataclass
class CitationPipelineConfig:
    # External dependencies (injected)
    embedder: Optional[Any] = None           # embed_query(text) → list[float]
    llm_fn: Optional[Callable[[str], str]] = None  # prompt → response

    # Claim extraction
    spacy_model: str = "en_core_web_sm"
    split_long_claims: bool = True

    # Evidence extraction
    evidence_config: EvidenceExtractorConfig = field(
        default_factory=EvidenceExtractorConfig
    )

    # Chunk mapping
    chunk_mapper_config: ChunkMapperConfig = field(
        default_factory=ChunkMapperConfig
    )

    # Page resolution
    pdf_base_dir: Optional[str | Path] = None
    resolve_pages: bool = True

    # Validation
    validator_config: CitationValidatorConfig = field(
        default_factory=CitationValidatorConfig
    )
    run_evidence_checker: bool = True
    evidence_checker_config: EvidenceCheckerConfig = field(
        default_factory=EvidenceCheckerConfig
    )

    # Formatting
    inline_config: InlineCitationConfig = field(
        default_factory=lambda: InlineCitationConfig(format=MarkerFormat.DOCUMENT)
    )
    bib_config: ReferenceBuilderConfig = field(
        default_factory=lambda: ReferenceBuilderConfig(format=BibFormat.PLAIN)
    )

    # Behaviour
    skip_unverified: bool = False    # exclude UNVERIFIED citations from output
    raise_on_empty: bool = False     # raise if no claims extracted


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

class CitationPipeline:
    """
    End-to-end citation pipeline.

    Instantiate via :meth:`from_config` or directly by supplying
    pre-built stage objects.

    Parameters
    ----------
    claim_extractor:     :class:`~citations.extraction.claim_extractor.ClaimExtractor`
    evidence_extractor:  :class:`~citations.extraction.evidence_extractor.EvidenceExtractor`
    chunk_mapper:        :class:`~citations.mapping.chunk_mapper.ChunkMapper`
    source_mapper:       :class:`~citations.mapping.source_mapper.SourceMapper`
    page_mapper:         Optional :class:`~citations.mapping.page_mapper.PageMapper`
    validator:           :class:`~citations.validation.citation_validator.CitationValidator`
    evidence_checker:    Optional :class:`~citations.validation.evidence_checker.EvidenceChecker`
    inline_formatter:    :class:`~citations.formatting.inline_citations.InlineCitationFormatter`
    reference_builder:   :class:`~citations.formatting.reference_builder.ReferenceBuilder`
    config:              :class:`CitationPipelineConfig` (used for behaviour flags).
    """

    def __init__(
        self,
        claim_extractor: ClaimExtractor,
        evidence_extractor: EvidenceExtractor,
        chunk_mapper: ChunkMapper,
        source_mapper: SourceMapper,
        page_mapper: Optional[PageMapper],
        validator: CitationValidator,
        evidence_checker: Optional[EvidenceChecker],
        inline_formatter: InlineCitationFormatter,
        reference_builder: ReferenceBuilder,
        config: CitationPipelineConfig,
    ) -> None:
        self._claim_extractor    = claim_extractor
        self._evidence_extractor = evidence_extractor
        self._chunk_mapper       = chunk_mapper
        self._source_mapper      = source_mapper
        self._page_mapper        = page_mapper
        self._validator          = validator
        self._evidence_checker   = evidence_checker
        self._inline_formatter   = inline_formatter
        self._reference_builder  = reference_builder
        self.cfg                 = config

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: CitationPipelineConfig,
        source_registry: Optional[SourceRegistry] = None,
    ) -> "CitationPipeline":
        """
        Factory: build a fully wired pipeline from a single config object.

        Parameters
        ----------
        config:          :class:`CitationPipelineConfig`
        source_registry: Optional pre-populated document metadata registry.
        """
        claim_extractor = ClaimExtractor(
            llm_fn=config.llm_fn,
            spacy_model=config.spacy_model,
            split_long_claims=config.split_long_claims,
        )
        evidence_extractor = EvidenceExtractor(
            embedder=config.embedder,
            llm_fn=config.llm_fn,
            config=config.evidence_config,
        )
        chunk_mapper = ChunkMapper(config=config.chunk_mapper_config)

        source_mapper = SourceMapper(registry=source_registry or SourceRegistry())

        page_mapper: Optional[PageMapper] = None
        if config.resolve_pages:
            page_mapper = PageMapper(pdf_base_dir=config.pdf_base_dir)

        validator = CitationValidator(
            embedder=config.embedder,
            config=config.validator_config,
        )
        evidence_checker: Optional[EvidenceChecker] = None
        if config.run_evidence_checker:
            evidence_checker = EvidenceChecker(config=config.evidence_checker_config)

        inline_formatter = InlineCitationFormatter(config=config.inline_config)
        reference_builder = ReferenceBuilder(config=config.bib_config)

        return cls(
            claim_extractor=claim_extractor,
            evidence_extractor=evidence_extractor,
            chunk_mapper=chunk_mapper,
            source_mapper=source_mapper,
            page_mapper=page_mapper,
            validator=validator,
            evidence_checker=evidence_checker,
            inline_formatter=inline_formatter,
            reference_builder=reference_builder,
            config=config,
        )

    # ------------------------------------------------------------------
    def run(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
    ) -> CitationResult:
        """
        Execute the full pipeline.

        Parameters
        ----------
        answer:
            The generated LLM answer text.
        chunks:
            List of retrieved chunk dicts.  Each must have at minimum:
            ``chunk_id``, ``doc_id``, ``text``/``chunk_text``.
            Optional: ``embedding``/``vector``, ``page_number``,
            ``section``, ``source``/``parent_doc``.

        Returns
        -------
        :class:`~citations.schemas.citation_result.CitationResult`
        """
        t0 = time.perf_counter()

        # ── Stage 1: Claim extraction ─────────────────────────────────
        logger.info("[CitationPipeline] Stage 1: claim extraction.")
        try:
            claims: list[Claim] = self._claim_extractor.extract(answer)
        except ValueError as exc:
            if self.cfg.raise_on_empty:
                raise
            logger.warning("Claim extraction failed: %s", exc)
            claims = []

        if not claims:
            logger.warning("[CitationPipeline] No claims extracted – returning uncited answer.")
            return self._empty_result(answer, t0)

        # ── Stage 2: Evidence matching ────────────────────────────────
        logger.info("[CitationPipeline] Stage 2: evidence matching (%d claims).", len(claims))
        evidence_map = self._evidence_extractor.extract(claims, chunks)

        # ── Stage 3: Chunk → Citation mapping ────────────────────────
        logger.info("[CitationPipeline] Stage 3: chunk mapping.")
        citations, uncited_claims = self._chunk_mapper.map(claims, evidence_map)

        # ── Stage 4: Source enrichment ────────────────────────────────
        logger.info("[CitationPipeline] Stage 4: source enrichment.")
        citations = self._source_mapper.enrich_all(citations)

        # ── Stage 5: Page resolution ──────────────────────────────────
        if self._page_mapper and citations:
            logger.info("[CitationPipeline] Stage 5: page resolution.")
            citations = self._page_mapper.resolve_all(citations)

        # ── Stage 6: Citation validation ──────────────────────────────
        logger.info("[CitationPipeline] Stage 6: citation validation.")
        validation_results = self._validator.validate_all(citations)

        # ── Stage 7: Deep evidence checks ────────────────────────────
        if self._evidence_checker:
            logger.info("[CitationPipeline] Stage 7: evidence checking.")
            validation_results = self._evidence_checker.check_all(
                citations, validation_results
            )

        # ── Filter unverified (optional) ─────────────────────────────
        if self.cfg.skip_unverified:
            vr_map = {vr.citation_id: vr for vr in validation_results}
            citations = [
                c for c in citations
                if vr_map.get(c.citation_id) is None
                or vr_map[c.citation_id].status != CitationStatus.UNVERIFIED
            ]
            logger.debug(
                "After skip_unverified filter: %d citations remain.", len(citations)
            )

        # ── Stage 8: Build reference list ────────────────────────────
        logger.info("[CitationPipeline] Stage 8: building references.")
        references = self._source_mapper.build_references(citations)

        # ── Stage 9: Inline marker insertion ─────────────────────────
        logger.info("[CitationPipeline] Stage 9: inserting inline markers.")
        cited_answer = self._inline_formatter.format(answer, citations, references)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "[CitationPipeline] Complete: %d citations, %d uncited, %.1fms.",
            len(citations), len(uncited_claims), elapsed_ms,
        )

        return CitationResult(
            answer=answer,
            cited_answer=cited_answer,
            citations=citations,
            references=references,
            validation_results=validation_results,
            uncited_claims=uncited_claims,
            processing_time_ms=round(elapsed_ms, 2),
        )

    # ------------------------------------------------------------------
    def build_bibliography(self, result: CitationResult) -> str:
        """Render the bibliography section from a CitationResult."""
        return self._reference_builder.build(result.references)

    def build_full_response(self, result: CitationResult) -> str:
        """
        Combine cited answer + bibliography into a single response string.
        """
        bib = self.build_bibliography(result)
        if not bib:
            return result.cited_answer
        return f"{result.cited_answer}\n\n{bib}"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_result(answer: str, t0: float) -> CitationResult:
        return CitationResult(
            answer=answer,
            cited_answer=answer,
            citations=[],
            references=[],
            validation_results=[],
            uncited_claims=[],
            processing_time_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
