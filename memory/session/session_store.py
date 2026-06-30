"""
Session store — high-level async interface for creating, loading,
updating, and expiring user sessions.

Thin orchestration layer above RedisSessionStore.  All heavy
serialisation logic stays in redis_store.py.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from memory.schemas.session_memory import (
    ConversationTurn,
    MessageRole,
    SessionMemory,
    SessionStatus,
)
from memory.storage.redis_store import RedisSessionStore

logger = logging.getLogger(__name__)


class SessionStore:
    """
    High-level session operations.

    Usage:
        store = SessionStore(redis_session_store)
        session = await store.create_session("user_123")
        session = await store.add_turn(session.session_id, MessageRole.USER, "Hello")
        await store.expire_session(session.session_id)
    """

    def __init__(self, redis_store: RedisSessionStore, default_ttl: int = 3600) -> None:
        self._store = redis_store
        self._default_ttl = default_ttl

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def create_session(
        self,
        user_id: str,
        ttl: Optional[int] = None,
        metadata: Optional[dict] = None,
    ) -> SessionMemory:
        """Create and persist a new session for *user_id*."""
        session = SessionMemory(
            user_id=user_id,
            ttl_seconds=ttl or self._default_ttl,
            metadata=metadata or {},
        )
        await self._store.save(session)
        logger.info("Session created: %s for user %s", session.session_id, user_id)
        return session

    async def get_session(self, session_id: str) -> Optional[SessionMemory]:
        """Load a session; returns None on miss or expiry."""
        return await self._store.load(session_id)

    async def get_or_create_session(
        self,
        user_id: str,
        ttl: Optional[int] = None,
    ) -> tuple[SessionMemory, bool]:
        """
        Return the user's active session or create a new one.

        Returns:
            (session, created)  where *created* is True if a new session was made.
        """
        existing = await self._store.get_active_session(user_id)
        if existing:
            return existing, False
        new_session = await self.create_session(user_id, ttl=ttl)
        return new_session, True

    async def save_session(self, session: SessionMemory) -> bool:
        """Persist an in-memory session object back to Redis."""
        return await self._store.save(session)

    async def expire_session(self, session_id: str, user_id: Optional[str] = None) -> bool:
        """
        Mark session as expired and remove from Redis.
        The caller is responsible for archiving to PostgreSQL if needed.
        """
        session = await self._store.load(session_id)
        if session:
            session.mark_expired()
            # Attempt a brief re-save so archiver can read the status;
            # then delete from Redis.
        deleted = await self._store.delete(session_id, user_id=user_id)
        logger.info("Session expired and removed: %s", session_id)
        return deleted

    # ------------------------------------------------------------------
    # Turn management
    # ------------------------------------------------------------------

    async def add_turn(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        token_count: Optional[int] = None,
        metadata: Optional[dict] = None,
        max_context_turns: int = 10,
    ) -> Optional[ConversationTurn]:
        """
        Append a conversation turn to the session and refresh its TTL.

        Returns the new ConversationTurn, or None if the session is not found.
        """
        session = await self._store.load(session_id)
        if session is None:
            logger.warning("add_turn: session not found %s", session_id)
            return None

        turn = session.add_turn(
            role=role,
            content=content,
            token_count=token_count,
            metadata=metadata or {},
        )
        session.slide_context_window(max_turns=max_context_turns)
        await self._store.save(session)
        return turn

    async def get_context_window(
        self, session_id: str
    ) -> list[ConversationTurn]:
        """Return the sliding context window for the current session."""
        session = await self._store.load(session_id)
        if session is None:
            return []
        return session.context_window

    async def get_full_history(
        self, session_id: str
    ) -> list[ConversationTurn]:
        """Return complete conversation history for the current session."""
        session = await self._store.load(session_id)
        if session is None:
            return []
        return session.conversation_history

    # ------------------------------------------------------------------
    # Session facts (pending long-term write)
    # ------------------------------------------------------------------

    async def append_session_fact(self, session_id: str, fact: str) -> bool:
        session = await self._store.load(session_id)
        if session is None:
            return False
        if fact not in session.session_facts:
            session.session_facts.append(fact)
            await self._store.save(session)
        return True

    async def drain_session_facts(self, session_id: str) -> list[str]:
        """
        Pop all pending facts from the session (for long-term memory write).
        Clears the list in Redis after reading.
        """
        session = await self._store.load(session_id)
        if session is None:
            return []
        facts = list(session.session_facts)
        session.session_facts.clear()
        await self._store.save(session)
        return facts

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def prune_user_sessions(self, user_id: str) -> int:
        return await self._store.prune_expired_for_user(user_id)
