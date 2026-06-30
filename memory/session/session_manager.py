"""
Session manager — orchestrates the full session lifecycle including
archival to PostgreSQL when a session expires or is explicitly closed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update

from memory.schemas.session_memory import MessageRole, SessionMemory, SessionStatus
from memory.session.session_store import SessionStore
from memory.storage.postgres_store import (
    ConversationTurnRow,
    DatabaseManager,
    SessionArchiveRow,
    UserMemoryRow,
)

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Full lifecycle manager for user sessions.

    Responsibilities:
      - create / resume sessions via SessionStore
      - add turns and refresh TTL
      - archive expired sessions to PostgreSQL
      - propagate session facts to long-term user memory

    Usage:
        manager = SessionManager(session_store)
        session = await manager.open_session("user_123")
        await manager.process_turn(session.session_id, MessageRole.USER, "Hi")
        await manager.close_and_archive(session.session_id)
    """

    def __init__(self, session_store: SessionStore) -> None:
        self._store = session_store

    # ------------------------------------------------------------------
    # Open / resume
    # ------------------------------------------------------------------

    async def open_session(
        self,
        user_id: str,
        ttl: Optional[int] = None,
        force_new: bool = False,
    ) -> SessionMemory:
        """
        Return an active session for *user_id*, reusing an existing one
        unless *force_new* is True.
        """
        if force_new:
            session = await self._store.create_session(user_id, ttl=ttl)
            logger.info("Forced new session %s for user %s", session.session_id, user_id)
            return session

        session, created = await self._store.get_or_create_session(user_id, ttl=ttl)
        if created:
            logger.info("New session %s for user %s", session.session_id, user_id)
        else:
            logger.debug("Resumed session %s for user %s", session.session_id, user_id)
        return session

    # ------------------------------------------------------------------
    # Turn processing
    # ------------------------------------------------------------------

    async def process_turn(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        token_count: Optional[int] = None,
        metadata: Optional[dict] = None,
        max_context_turns: int = 10,
    ):
        """Append a turn and persist."""
        turn = await self._store.add_turn(
            session_id,
            role=role,
            content=content,
            token_count=token_count,
            metadata=metadata,
            max_context_turns=max_context_turns,
        )
        if turn is None:
            logger.warning("process_turn: session %s not found", session_id)
        return turn

    # ------------------------------------------------------------------
    # Close and archive
    # ------------------------------------------------------------------

    async def close_and_archive(
        self,
        session_id: str,
        user_id: str,
    ) -> bool:
        """
        1. Load session from Redis
        2. Drain facts → write to UserMemoryRow
        3. Write SessionArchiveRow + ConversationTurnRows to PostgreSQL
        4. Delete from Redis
        """
        session = await self._store.get_session(session_id)
        if session is None:
            logger.warning("close_and_archive: session %s not found", session_id)
            return False

        session.mark_archived()

        # Drain pending facts
        facts = await self._store.drain_session_facts(session_id)

        async with DatabaseManager.get_session() as db:
            try:
                await self._archive_session(db, session)
                await self._archive_turns(db, session)
                if facts:
                    await self._promote_facts(db, user_id, facts, session_id)
                await self._update_user_counters(db, user_id, session)
                await db.commit()
            except Exception:
                await db.rollback()
                logger.exception("Failed to archive session %s", session_id)
                return False

        # Remove from Redis
        await self._store.expire_session(session_id, user_id=user_id)
        logger.info("Session %s archived for user %s", session_id, user_id)
        return True

    # ------------------------------------------------------------------
    # Internal archive helpers
    # ------------------------------------------------------------------

    async def _archive_session(self, db, session: SessionMemory) -> None:
        row = SessionArchiveRow(
            session_id=session.session_id,
            user_id=session.user_id,
            status=session.status,
            message_count=session.message_count,
            session_blob=session.model_dump(mode="json"),
            created_at=session.created_at,
            last_activity=session.last_activity,
        )
        db.add(row)

    async def _archive_turns(self, db, session: SessionMemory) -> None:
        for turn in session.conversation_history:
            row = ConversationTurnRow(
                turn_id=turn.id,
                session_id=session.session_id,
                user_id=session.user_id,
                role=turn.role,
                content=turn.content,
                token_count=turn.token_count,
                timestamp=turn.timestamp,
                extra=turn.metadata,
            )
            db.add(row)

    async def _promote_facts(
        self,
        db,
        user_id: str,
        facts: list[str],
        session_id: str,
    ) -> None:
        """Append new facts into the user's JSONB memory_blob."""
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        result = await db.execute(
            select(UserMemoryRow).where(UserMemoryRow.user_id == user_id)
        )
        row = result.scalar_one_or_none()
        if row is None:
            return

        blob = row.memory_blob or {}
        existing_facts = blob.get("facts", [])
        existing_texts = {f.get("fact", "").lower() for f in existing_facts}
        for fact_text in facts:
            if fact_text.lower() not in existing_texts:
                existing_facts.append(
                    {
                        "fact": fact_text,
                        "confidence": 1.0,
                        "source_session_id": session_id,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
        blob["facts"] = existing_facts
        row.memory_blob = blob

    async def _update_user_counters(
        self, db, user_id: str, session: SessionMemory
    ) -> None:
        result = await db.execute(
            select(UserMemoryRow).where(UserMemoryRow.user_id == user_id)
        )
        row = result.scalar_one_or_none()
        if row:
            row.total_sessions += 1
            row.total_messages += session.message_count
