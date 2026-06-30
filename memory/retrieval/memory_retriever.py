"""
Memory retriever — fetches and ranks memory fragments relevant to the
current user query for injection into the LLM context.

Retrieval layers (in priority order):
  1. Active session context window  (Redis)
  2. Long-term user facts           (PostgreSQL JSONB)
  3. Recent archived turns          (PostgreSQL)
  4. Keyword-matched archived turns (PostgreSQL ILIKE)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from memory.schemas.session_memory import ConversationTurn, MessageRole
from memory.schemas.user_memory import UserFact, UserMemory
from memory.session.session_store import SessionStore
from memory.users.history_manager import HistoryManager
from memory.users.user_profile import UserProfile

logger = logging.getLogger(__name__)


@dataclass
class RetrievedMemory:
    """Ranked bundle of memory fragments for a single retrieval call."""

    user_id: str
    query: str

    # Session-level (hot)
    context_window: list[ConversationTurn] = field(default_factory=list)

    # Long-term user facts
    relevant_facts: list[UserFact] = field(default_factory=list)

    # Archived turn snippets
    recent_turns: list[ConversationTurn] = field(default_factory=list)
    keyword_matches: list[ConversationTurn] = field(default_factory=list)

    # Metadata
    session_id: Optional[str] = None
    total_fragments: int = 0

    def all_fragments(self) -> list[ConversationTurn]:
        """Flat list of all retrieved turn fragments, deduped by turn ID."""
        seen: set[str] = set()
        result: list[ConversationTurn] = []
        for turn in (
            self.context_window + self.recent_turns + self.keyword_matches
        ):
            if turn.id not in seen:
                seen.add(turn.id)
                result.append(turn)
        return result


class MemoryRetriever:
    """
    Assembles a RetrievedMemory bundle for a given (user_id, query) pair.

    Usage:
        retriever = MemoryRetriever(session_store, user_profile, history_mgr)
        memory = await retriever.retrieve(
            user_id="u1",
            session_id="sess_abc",
            query="Tell me about my last project",
        )
    """

    def __init__(
        self,
        session_store: SessionStore,
        user_profile: UserProfile,
        history_manager: HistoryManager,
        max_context_turns: int = 10,
        max_recent_archived: int = 5,
        max_keyword_matches: int = 5,
        max_facts: int = 10,
    ) -> None:
        self._sessions = session_store
        self._profiles = user_profile
        self._history = history_manager
        self._max_ctx = max_context_turns
        self._max_recent = max_recent_archived
        self._max_kw = max_keyword_matches
        self._max_facts = max_facts

    # ------------------------------------------------------------------
    # Main retrieval
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        user_id: str,
        query: str,
        session_id: Optional[str] = None,
        include_keyword_search: bool = True,
    ) -> RetrievedMemory:
        bundle = RetrievedMemory(user_id=user_id, query=query, session_id=session_id)

        # 1. Session context window
        if session_id:
            bundle.context_window = await self._sessions.get_context_window(session_id)
            logger.debug(
                "Retrieved %d session turns for session %s",
                len(bundle.context_window),
                session_id,
            )

        # 2. Long-term facts
        user_mem: Optional[UserMemory] = await self._profiles.get(user_id)
        if user_mem:
            bundle.relevant_facts = self._rank_facts(user_mem, query)[: self._max_facts]

        # 3. Recent archived turns (from PostgreSQL)
        bundle.recent_turns = await self._history.get_recent_turns(
            user_id, limit=self._max_recent
        )

        # 4. Keyword matches from archives
        if include_keyword_search and query.strip():
            keywords = self._extract_keywords(query)
            if keywords:
                bundle.keyword_matches = await self._history.search_turns(
                    user_id, keywords, limit=self._max_kw
                )

        bundle.total_fragments = (
            len(bundle.context_window)
            + len(bundle.relevant_facts)
            + len(bundle.recent_turns)
            + len(bundle.keyword_matches)
        )
        logger.debug(
            "MemoryRetriever: %d total fragments for user %s",
            bundle.total_fragments,
            user_id,
        )
        return bundle

    # ------------------------------------------------------------------
    # Fact ranking
    # ------------------------------------------------------------------

    def _rank_facts(self, user_mem: UserMemory, query: str) -> list[UserFact]:
        """
        Simple keyword overlap ranking for facts.
        Replace with embedding similarity for production semantic retrieval.
        """
        query_tokens = set(query.lower().split())
        scored: list[tuple[float, UserFact]] = []
        for fact in user_mem.valid_facts():
            fact_tokens = set(fact.fact.lower().split())
            overlap = len(query_tokens & fact_tokens)
            score = fact.confidence * (1 + overlap * 0.2)
            scored.append((score, fact))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored]

    # ------------------------------------------------------------------
    # Keyword extraction (lightweight)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keywords(query: str, max_words: int = 5) -> str:
        """
        Extract the most informative words from a query as a search string.
        Strips common stop words.
        """
        _STOP = {
            "the", "a", "an", "is", "it", "in", "on", "at", "to",
            "for", "of", "and", "or", "with", "my", "me", "i",
            "what", "how", "why", "when", "where", "who",
        }
        tokens = [w.strip("?.,!") for w in query.lower().split()]
        keywords = [t for t in tokens if t and t not in _STOP]
        return " ".join(keywords[:max_words])
