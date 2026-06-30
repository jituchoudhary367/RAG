"""
output_validator.py
-------------------
Post-parse validation layer that enforces business-level rules beyond
what Pydantic schema validation can express.

Rules applied
-------------
1. Answer must not be suspiciously short (< MIN_ANSWER_CHARS) unless it is
   the canonical refusal phrase.
2. Every cited chunk_id must exist in the retrieved context set.
3. Answer must not contain obvious hallucination markers (e.g. "As of 2023,")
   unless allowed by configuration.
4. Citations list must not be empty for non-refusal answers (configurable).

The validator is intentionally decoupled from the parser so each can be
tested independently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from generation.prompts.refusal_prompt import is_refusal
from generation.schemas.answer_response import GenerationStatus, RawLLMOutput

logger = logging.getLogger(__name__)

# Patterns that suggest the model drifted outside the provided context.
_HALLUCINATION_MARKERS = (
    "as of my knowledge",
    "based on my training",
    "according to wikipedia",
    "as of 2023",
    "as of 2024",
    "as of 2025",
)


@dataclass
class ValidationConfig:
    min_answer_chars: int = 10
    require_citations: bool = True
    allow_hallucination_markers: bool = False
    valid_chunk_ids: Set[str] = field(default_factory=set)


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class OutputValidator:
    """
    Validate a :class:`RawLLMOutput` against a :class:`ValidationConfig`.

    Parameters
    ----------
    config:
        Validation configuration.  Can be updated between calls.
    """

    def __init__(self, config: Optional[ValidationConfig] = None) -> None:
        self.config = config or ValidationConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        output: RawLLMOutput,
        context_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> ValidationResult:
        """
        Run all validation checks on *output*.

        Parameters
        ----------
        output:
            Parsed LLM output to validate.
        context_chunks:
            The retrieved chunks passed to the model; used for citation
            cross-referencing.  When provided, overrides
            ``config.valid_chunk_ids``.

        Returns
        -------
        ValidationResult
            ``is_valid=True`` only when all checks pass.
        """
        errors: List[str] = []
        warnings: List[str] = []

        # Resolve valid chunk ids
        valid_ids: Set[str] = self.config.valid_chunk_ids.copy()
        if context_chunks:
            valid_ids = {c["chunk_id"] for c in context_chunks}

        # 1. Refusal short-circuit — refusals are always structurally valid
        if is_refusal(output.answer):
            logger.debug("Validation: answer is a refusal; skipping content checks.")
            return ValidationResult(is_valid=True, warnings=["Answer is a refusal."])

        # 2. Minimum answer length
        if len(output.answer.strip()) < self.config.min_answer_chars:
            errors.append(
                f"Answer is too short ({len(output.answer)} chars, "
                f"minimum {self.config.min_answer_chars})."
            )

        # 3. Citation presence
        if self.config.require_citations and not output.citations:
            errors.append("Non-refusal answer must include at least one citation.")

        # 4. Citation cross-reference
        if valid_ids:
            for cite in output.citations:
                cid = cite.get("chunk_id", "")
                if cid not in valid_ids:
                    errors.append(
                        f"Citation references unknown chunk_id '{cid}'. "
                        "This chunk was not in the retrieved context."
                    )

        # 5. Hallucination marker detection
        if not self.config.allow_hallucination_markers:
            lower = output.answer.lower()
            found = [m for m in _HALLUCINATION_MARKERS if m in lower]
            if found:
                warnings.append(
                    f"Answer may contain out-of-context knowledge: {found}"
                )

        is_valid = len(errors) == 0
        if not is_valid:
            logger.warning("Validation failed: %s", errors)
        if warnings:
            logger.debug("Validation warnings: %s", warnings)

        return ValidationResult(is_valid=is_valid, errors=errors, warnings=warnings)
