"""
History manager — async query interface for archived conversation data
stored in the `conversation_turns` and `session_archives` PostgreSQL tables.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import and_, desc, func, select

from memory.schemas.session_memory import ConversationTurn, MessageRole
from memory.storage.postgres_store import (
    ConversationTurnRow,
    DatabaseManager,
    SessionArchiveRow,
)

logger = logging.getLogger(__name__)


class HistoryManager:
    """
    Read-only (and limited write) interface for long-term conversation history.

    Usage:
        mgr = HistoryManager()
        recent = await mgr.get_recent_turns("user_123", limit=20)
        sessions = await mgr.get_user_sessions("user_123", limit=5)
        stats = await mgr.get_user_stats("user_123")
    """

    # ------------------------------------------------------------------
    # Turn queries
    # ------------------------------------------------------------------

    async def get_recent_turns(
        self,
        user_id: str,
        limit: int = 20,
        role: Optional[MessageRole] = None,
        since: Optional[datetime] = None,
    ) -> list[ConversationTurn]:
        """
        Return the *limit* most recent turns for *user_id* from PostgreSQL.
        Filters by role and/or timestamp when provided.
        """
        filters = [ConversationTurnRow.user_id == user_id]
        if role:
            filters.append(ConversationTurnRow.role == role.value)
        if since:
            filters.append(ConversationTurnRow.timestamp >= since)

        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(ConversationTurnRow)
                .where(and_(*filters))
                .order_by(desc(ConversationTurnRow.timestamp))
                .limit(limit)
            )
            rows = result.scalars().all()

        # Return in chronological order
        rows = list(reversed(rows))
        return [self._row_to_turn(r) for r in rows]

    async def get_session_turns(self, session_id: str) -> list[ConversationTurn]:
        """Return all turns for a specific archived session, in order."""
        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(ConversationTurnRow)
                .where(ConversationTurnRow.session_id == session_id)
                .order_by(ConversationTurnRow.timestamp)
            )
            rows = result.scalars().all()
        return [self._row_to_turn(r) for r in rows]

    async def search_turns(
        self,
        user_id: str,
        keyword: str,
        limit: int = 20,
    ) -> list[ConversationTurn]:
        """
        Full-text keyword search over turn content using PostgreSQL ILIKE.
        For production with large datasets, replace with a tsvector GIN index.
        """
        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(ConversationTurnRow)
                .where(
                    and_(
                        ConversationTurnRow.user_id == user_id,
                        ConversationTurnRow.content.ilike(f"%{keyword}%"),
                    )
                )
                .order_by(desc(ConversationTurnRow.timestamp))
                .limit(limit)
            )
            rows = result.scalars().all()
        return [self._row_to_turn(r) for r in rows]

    # ------------------------------------------------------------------
    # Session queries
    # ------------------------------------------------------------------

    async def get_user_sessions(
        self,
        user_id: str,
        limit: int = 10,
        since: Optional[datetime] = None,
    ) -> list[dict]:
        """
        Return summary dicts for archived sessions (without full blobs).
        """
        filters = [SessionArchiveRow.user_id == user_id]
        if since:
            filters.append(SessionArchiveRow.created_at >= since)

        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(
                    SessionArchiveRow.session_id,
                    SessionArchiveRow.status,
                    SessionArchiveRow.message_count,
                    SessionArchiveRow.created_at,
                    SessionArchiveRow.last_activity,
                    SessionArchiveRow.archived_at,
                )
                .where(and_(*filters))
                .order_by(desc(SessionArchiveRow.created_at))
                .limit(limit)
            )
            rows = result.all()

        return [
            {
                "session_id": r.session_id,
                "status": r.status,
                "message_count": r.message_count,
                "created_at": r.created_at.isoformat(),
                "last_activity": r.last_activity.isoformat(),
                "archived_at": r.archived_at.isoformat(),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Aggregated stats
    # ------------------------------------------------------------------

    async def get_user_stats(self, user_id: str) -> dict:
        async with DatabaseManager.get_session() as db:
            turn_count = await db.scalar(
                select(func.count())
                .select_from(ConversationTurnRow)
                .where(ConversationTurnRow.user_id == user_id)
            )
            session_count = await db.scalar(
                select(func.count())
                .select_from(SessionArchiveRow)
                .where(SessionArchiveRow.user_id == user_id)
            )
            first_seen = await db.scalar(
                select(func.min(ConversationTurnRow.timestamp))
                .where(ConversationTurnRow.user_id == user_id)
            )
            last_seen = await db.scalar(
                select(func.max(ConversationTurnRow.timestamp))
                .where(ConversationTurnRow.user_id == user_id)
            )

        return {
            "user_id": user_id,
            "total_archived_turns": turn_count or 0,
            "total_archived_sessions": session_count or 0,
            "first_seen": first_seen.isoformat() if first_seen else None,
            "last_seen": last_seen.isoformat() if last_seen else None,
        }

    # ------------------------------------------------------------------
    # Deletion (GDPR / right-to-erasure)
    # ------------------------------------------------------------------

    async def delete_user_history(self, user_id: str) -> int:
        """
        Hard-delete all conversation turns and session archives for *user_id*.
        Returns the number of turn rows deleted.
        """
        from sqlalchemy import delete as sa_delete

        async with DatabaseManager.get_session() as db:
            turn_result = await db.execute(
                sa_delete(ConversationTurnRow).where(
                    ConversationTurnRow.user_id == user_id
                )
            )
            await db.execute(
                sa_delete(SessionArchiveRow).where(
                    SessionArchiveRow.user_id == user_id
                )
            )
            await db.commit()

        deleted = turn_result.rowcount or 0
        logger.info("Deleted %d turn rows for user %s (GDPR)", deleted, user_id)
        return deleted

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_turn(row: ConversationTurnRow) -> ConversationTurn:
        return ConversationTurn(
            id=row.turn_id,
            role=row.role,
            content=row.content,
            token_count=row.token_count,
            timestamp=row.timestamp,
            metadata=row.extra or {},
        )
