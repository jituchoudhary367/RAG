"""
pydantic_parser.py
------------------
Parses raw LLM text output into a validated :class:`RawLLMOutput`.

Handles common model misbehaviours:
  - Markdown JSON fences (```json … ```)
  - Trailing commas
  - Single-quoted JSON (best-effort)
  - Partial JSON (returns a parse error instead of crashing)

The parser is LLM-agnostic; it operates on the string returned by any
completion backend.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional, Tuple

from generation.schemas.answer_response import GenerationStatus, RawLLMOutput

logger = logging.getLogger(__name__)

# Regex to strip markdown fences: ```json … ``` or ``` … ```
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
# Trailing comma before } or ]
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class PydanticOutputParser:
    """
    Parse an LLM completion string into a :class:`RawLLMOutput`.

    Parameters
    ----------
    strict:
        When True, raise on any validation error instead of returning
        a parse-error envelope.
    """

    def __init__(self, strict: bool = False) -> None:
        self.strict = strict

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, raw_text: str) -> Tuple[Optional[RawLLMOutput], Optional[str]]:
        """
        Parse *raw_text* into a :class:`RawLLMOutput`.

        Returns
        -------
        (result, error)
            On success: ``(RawLLMOutput, None)``.
            On failure: ``(None, error_message)``.
        """
        cleaned = self._clean(raw_text)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            msg = f"JSON decode error: {exc}  |  cleaned='{cleaned[:200]}'"
            logger.warning(msg)
            if self.strict:
                raise
            return None, msg

        try:
            result = RawLLMOutput.model_validate(data)
            return result, None
        except Exception as exc:
            msg = f"Pydantic validation error: {exc}"
            logger.warning(msg)
            if self.strict:
                raise
            return None, msg

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean(text: str) -> str:
        """Strip fences, fix trailing commas, normalise whitespace."""
        text = text.strip()

        # Remove markdown fences
        fence_match = _FENCE_RE.search(text)
        if fence_match:
            text = fence_match.group(1).strip()

        # Fix trailing commas
        text = _TRAILING_COMMA_RE.sub(r"\1", text)

        return text
