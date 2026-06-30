"""
Memory pipeline — LangGraph-style state machine orchestrating the full
User Message → Session Lookup → User Memory Lookup → Context Build →
LLM → Memory Update flow.

Graph nodes:
  load_session      → Redis session lookup / creation
  load_user_memory  → PostgreSQL user profile load
  retrieve_memory   → MemoryRetriever (facts + archived turns)
  build_context     → ContextBuilder → SessionContext
  invoke_llm        → caller-supplied async LLM callable
  update_memory     → append turn, extract facts, persist session

State is a typed TypedDict passed between nodes; each node returns a
partial update dict that is merged into the shared state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from memory.retrieval.context_builder import ContextBuilder
from memory.retrieval.memory_retriever import MemoryRetriever, RetrievedMemory
from memory.schemas.session_memory import (
    MessageRole,
    SessionContext,
    SessionMemory,
)
from memory.schemas.user_memory import UserMemory
from memory.session.session_manager import SessionManager
from memory.session.session_store import SessionStore
from memory.users.history_manager import HistoryManager
from memory.users.user_profile import UserProfile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline state
# ---------------------------------------------------------------------------

@dataclass
class MemoryPipelineState:
    """Mutable state object passed through pipeline nodes."""

    # Inputs
    user_id: str
    user_message: str
    session_id: Optional[str] = None

    # Loaded data
    session: Optional[SessionMemory] = None
    user_memory: Optional[UserMemory] = None
    retrieved: Optional[RetrievedMemory] = None
    context: Optional[SessionContext] = None

    # LLM IO
    llm_messages: list[dict] = field(default_factory=list)
    llm_response: Optional[str] = None
    response_token_count: Optional[int] = None

    # Errors
    errors: list[str] = field(default_factory=list)

    # Runtime flags
    session_created: bool = False
    memory_updated: bool = False

    def has_errors(self) -> bool:
        return len(self.errors) > 0


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class MemoryPipeline:
    """
    Orchestrates the full memory-augmented request lifecycle.

    Each node is an async method that mutates *state* in-place and
    returns it.  Errors are accumulated rather than raised so the pipeline
    can degrade gracefully (e.g. Redis outage → skip session context).

    Usage:
        llm_fn = async def call_llm(messages): return {"text": "...", "usage": {...}}

        pipeline = MemoryPipeline(
            session_store=...,
            session_manager=...,
            user_profile=...,
            history_manager=...,
            llm_fn=llm_fn,
        )
        state = await pipeline.run(user_id="u1", user_message="Hello")
        print(state.llm_response)
    """

    def __init__(
        self,
        session_store: SessionStore,
        session_manager: SessionManager,
        user_profile: UserProfile,
        history_manager: HistoryManager,
        llm_fn: Callable,                   # async (messages: list[dict]) -> dict
        context_builder: Optional[ContextBuilder] = None,
        retriever: Optional[MemoryRetriever] = None,
        base_system_prompt: str = "",
        max_context_turns: int = 10,
        extract_facts_fn: Optional[Callable] = None,  # async (text) -> list[str]
    ) -> None:
        self._sessions = session_store
        self._session_mgr = session_manager
        self._profiles = user_profile
        self._history = history_manager
        self._llm = llm_fn
        self._ctx_builder = context_builder or ContextBuilder()
        self._retriever = retriever or MemoryRetriever(
            session_store, user_profile, history_manager
        )
        self._base_system = base_system_prompt
        self._max_ctx_turns = max_context_turns
        self._extract_facts = extract_facts_fn

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        user_id: str,
        user_message: str,
        session_id: Optional[str] = None,
    ) -> MemoryPipelineState:
        state = MemoryPipelineState(
            user_id=user_id,
            user_message=user_message,
            session_id=session_id,
        )

        nodes = [
            self._node_load_session,
            self._node_load_user_memory,
            self._node_retrieve_memory,
            self._node_build_context,
            self._node_invoke_llm,
            self._node_update_memory,
        ]

        for node in nodes:
            try:
                state = await node(state)
            except Exception as exc:
                logger.exception("Pipeline node %s failed: %s", node.__name__, exc)
                state.errors.append(f"{node.__name__}: {exc}")
                # Continue to next node — degrade gracefully

        return state

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    async def _node_load_session(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """Load or create the active session from Redis."""
        if state.session_id:
            session = await self._sessions.get_session(state.session_id)
            if session and not session.is_expired():
                state.session = session
                return state

        session, created = await self._sessions.get_or_create_session(
            state.user_id
        )
        state.session = session
        state.session_id = session.session_id
        state.session_created = created
        logger.debug(
            "Session %s (created=%s) for user %s",
            state.session_id,
            created,
            state.user_id,
        )
        return state

    async def _node_load_user_memory(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """Load long-term user memory from PostgreSQL."""
        state.user_memory = await self._profiles.get_or_create(state.user_id)
        logger.debug("Loaded user memory for %s", state.user_id)
        return state

    async def _node_retrieve_memory(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """Retrieve relevant memory fragments for the current query."""
        state.retrieved = await self._retriever.retrieve(
            user_id=state.user_id,
            query=state.user_message,
            session_id=state.session_id,
        )
        return state

    async def _node_build_context(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """Assemble the LLM context from retrieved memory."""
        if state.retrieved is None:
            state.errors.append("build_context: no retrieved memory")
            return state

        state.context = await self._ctx_builder.build(
            state.retrieved,
            user_memory=state.user_memory,
            base_system_prompt=self._base_system,
        )
        # Append current user message to messages list
        state.llm_messages = self._ctx_builder.to_langchain_messages(state.context)
        state.llm_messages.append(
            {"role": MessageRole.USER, "content": state.user_message}
        )
        return state

    async def _node_invoke_llm(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """Call the LLM and store the response."""
        if not state.llm_messages:
            state.errors.append("invoke_llm: empty message list")
            return state

        response = await self._llm(state.llm_messages)
        state.llm_response = response.get("text") or response.get("content", "")
        usage = response.get("usage", {})
        state.response_token_count = usage.get("completion_tokens")
        logger.debug("LLM responded (%d chars)", len(state.llm_response or ""))
        return state

    async def _node_update_memory(
        self, state: MemoryPipelineState
    ) -> MemoryPipelineState:
        """
        1. Append user turn + assistant turn to session
        2. Extract facts from assistant response
        3. Persist session to Redis
        4. Update user message counter in PostgreSQL
        """
        if state.session is None:
            state.errors.append("update_memory: no session")
            return state

        # Add user turn
        await self._sessions.add_turn(
            state.session_id,
            role=MessageRole.USER,
            content=state.user_message,
            max_context_turns=self._max_ctx_turns,
        )

        # Add assistant turn
        if state.llm_response:
            await self._sessions.add_turn(
                state.session_id,
                role=MessageRole.ASSISTANT,
                content=state.llm_response,
                token_count=state.response_token_count,
                max_context_turns=self._max_ctx_turns,
            )

        # Fact extraction (optional)
        if self._extract_facts and state.llm_response:
            try:
                facts = await self._extract_facts(state.llm_response)
                for fact in facts:
                    await self._sessions.append_session_fact(
                        state.session_id, fact
                    )
            except Exception as exc:
                logger.warning("Fact extraction failed: %s", exc)

        # Update long-term message counter
        if state.user_memory:
            state.user_memory.increment_messages(count=2)
            await self._profiles.save(state.user_memory)

        state.memory_updated = True
        return state
