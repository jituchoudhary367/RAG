"""
Context builder — converts a RetrievedMemory bundle into a structured
SessionContext ready for injection into the LLM prompt.

Responsibilities:
  - Format user facts as a system prompt preamble
  - Serialize conversation turns into LangChain-compatible message dicts
  - Enforce a token budget (approximate word-count proxy when no tokenizer)
  - Produce a SessionContext object consumed by the memory pipeline
"""

from __future__ import annotations

import logging
from typing import Optional

from memory.retrieval.memory_retriever import RetrievedMemory
from memory.schemas.session_memory import (
    ConversationTurn,
    MessageRole,
    SessionContext,
)
from memory.schemas.user_memory import UserMemory

logger = logging.getLogger(__name__)

_APPROX_CHARS_PER_TOKEN = 4  # rough proxy: 1 token ≈ 4 chars


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // _APPROX_CHARS_PER_TOKEN)


class ContextBuilder:
    """
    Assembles a SessionContext from retrieved memory fragments.

    Usage:
        builder = ContextBuilder(max_token_budget=2048)
        ctx = await builder.build(retrieved_memory, user_memory=user_mem)
        # ctx.system_prompt, ctx.recent_turns, ctx.injected_facts ready for LLM
    """

    def __init__(
        self,
        max_token_budget: int = 2048,
        include_facts_in_system: bool = True,
        include_preferences_summary: bool = True,
    ) -> None:
        self._budget = max_token_budget
        self._facts_in_system = include_facts_in_system
        self._prefs_summary = include_preferences_summary

    # ------------------------------------------------------------------
    # Main build
    # ------------------------------------------------------------------

    async def build(
        self,
        retrieved: RetrievedMemory,
        user_memory: Optional[UserMemory] = None,
        base_system_prompt: str = "",
    ) -> SessionContext:
        ctx = SessionContext()
        remaining_budget = self._budget

        # 1. Base system prompt
        system_parts: list[str] = []
        if base_system_prompt:
            system_parts.append(base_system_prompt)
            remaining_budget -= _approx_tokens(base_system_prompt)

        # 2. User preferences summary
        if self._prefs_summary and user_memory:
            prefs_text = self._format_preferences(user_memory)
            if _approx_tokens(prefs_text) <= remaining_budget:
                system_parts.append(prefs_text)
                remaining_budget -= _approx_tokens(prefs_text)
                ctx.user_preferences_summary = prefs_text

        # 3. Injected facts
        fact_lines: list[str] = []
        for fact in retrieved.relevant_facts:
            line = f"- {fact.fact}"
            cost = _approx_tokens(line)
            if cost > remaining_budget:
                break
            fact_lines.append(line)
            ctx.injected_facts.append(fact.fact)
            remaining_budget -= cost

        if fact_lines and self._facts_in_system:
            facts_block = "Known facts about the user:\n" + "\n".join(fact_lines)
            system_parts.append(facts_block)

        ctx.system_prompt = "\n\n".join(filter(None, system_parts))

        # 4. Conversation turns (context window first, then recent archived)
        all_turns = list(retrieved.context_window)
        # Append archived turns not already in context window
        ctx_ids = {t.id for t in retrieved.context_window}
        for turn in retrieved.recent_turns:
            if turn.id not in ctx_ids:
                all_turns.append(turn)

        # Fit turns within budget (newest first, then reverse)
        selected: list[ConversationTurn] = []
        for turn in reversed(all_turns):
            cost = _approx_tokens(turn.content)
            if cost > remaining_budget:
                break
            selected.append(turn)
            remaining_budget -= cost

        ctx.recent_turns = list(reversed(selected))
        ctx.token_budget_used = self._budget - remaining_budget

        logger.debug(
            "ContextBuilder: %d turns, %d facts, ~%d tokens used",
            len(ctx.recent_turns),
            len(ctx.injected_facts),
            ctx.token_budget_used,
        )
        return ctx

    # ------------------------------------------------------------------
    # LangChain-compatible serialisation
    # ------------------------------------------------------------------

    def to_langchain_messages(self, ctx: SessionContext) -> list[dict]:
        """
        Convert a SessionContext to a list of LangChain message dicts.

        Format:
            [{"role": "system", "content": "..."}, {"role": "user", ...}, ...]
        """
        messages: list[dict] = []
        if ctx.system_prompt:
            messages.append({"role": "system", "content": ctx.system_prompt})
        for turn in ctx.recent_turns:
            messages.append({"role": turn.role, "content": turn.content})
        return messages

    def to_openai_messages(self, ctx: SessionContext) -> list[dict]:
        """Alias — same format as LangChain for OpenAI-compatible clients."""
        return self.to_langchain_messages(ctx)

    # ------------------------------------------------------------------
    # Internal formatters
    # ------------------------------------------------------------------

    @staticmethod
    def _format_preferences(user_memory: UserMemory) -> str:
        prefs = user_memory.preferences
        lines = [
            f"Language: {prefs.language}",
            f"Response style: {prefs.response_style}",
            f"Citations: {'enabled' if prefs.citations_enabled else 'disabled'}",
        ]
        if prefs.timezone != "UTC":
            lines.append(f"Timezone: {prefs.timezone}")
        return "User preferences:\n" + "\n".join(f"- {l}" for l in lines)
