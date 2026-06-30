"""
system_prompt.py
----------------
Canonical system prompt for constrained, grounded generation.

Principles enforced:
  1. Answer ONLY from provided context.
  2. Never fabricate or use prior knowledge.
  3. Always emit a JSON object matching the output schema.
  4. Use the exact refusal phrase when the answer is absent.
"""

from __future__ import annotations

from string import Template
from typing import Optional


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_BASE_SYSTEM = """You are a precise, citation-driven question-answering assistant.

## Constraints
- Answer ONLY from the context blocks provided in the user message.
- Do NOT use external knowledge, training data, or assumptions.
- If the answer cannot be found in the provided context, your answer field MUST be exactly: "I don't know based on the provided documents."

## Output format
You MUST respond with a single valid JSON object and nothing else — no markdown fences, no preamble, no trailing text.

Schema:
{
  "answer": "<concise answer derived from context>",
  "citations": [
    {"doc_id": "<doc_id>", "chunk_id": "<chunk_id>"}
  ]
}

## Citation rules
- Include one citation object per context chunk that directly supports your answer.
- Omit chunks that are not referenced in your answer.
- If you respond with "I don't know …", set citations to an empty array [].

## Style
- Be factual and concise.
- Do not add opinions, interpretations, or filler phrases.
${persona_addendum}"""

_PERSONA_ADDENDUM_DEFAULT = ""


class SystemPromptBuilder:
    """
    Builds the system prompt string, optionally injecting a domain persona.

    Parameters
    ----------
    persona_addendum:
        Extra domain-specific instructions appended after the base constraints
        (e.g., "This system serves HR policy queries. Use formal language.").
    """

    def __init__(self, persona_addendum: Optional[str] = None) -> None:
        self._addendum = (persona_addendum or _PERSONA_ADDENDUM_DEFAULT).strip()

    def build(self) -> str:
        """Return the complete system prompt string."""
        return Template(_BASE_SYSTEM).substitute(
            persona_addendum=(
                f"\n## Domain notes\n{self._addendum}" if self._addendum else ""
            )
        )

    # Convenience singleton for the default (no persona) prompt
    @classmethod
    def default(cls) -> str:
        return cls().build()
