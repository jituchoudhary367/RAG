"""
User profile repository — async CRUD for long-term UserMemory records
persisted as JSONB in PostgreSQL.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from memory.schemas.user_memory import UserMemory, UserPreferences
from memory.storage.postgres_store import DatabaseManager, UserMemoryRow

logger = logging.getLogger(__name__)


class UserProfile:
    """
    Repository for UserMemory long-term persistence.

    Usage:
        profile = UserProfile()
        mem = await profile.get_or_create("user_123")
        mem.preferences.language = "Spanish"
        await profile.save(mem)
    """

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get(self, user_id: str) -> Optional[UserMemory]:
        """Return the UserMemory for *user_id*, or None if not found."""
        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(UserMemoryRow).where(UserMemoryRow.user_id == user_id)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            return self._row_to_model(row)

    async def get_or_create(self, user_id: str) -> UserMemory:
        """Return existing UserMemory or create a default one."""
        existing = await self.get(user_id)
        if existing:
            return existing
        new_mem = UserMemory(user_id=user_id)
        await self.save(new_mem)
        logger.info("Created user memory for %s", user_id)
        return new_mem

    async def get_batch(self, user_ids: list[str]) -> dict[str, UserMemory]:
        """Batch-load user memories.  Returns dict keyed by user_id."""
        async with DatabaseManager.get_session() as db:
            result = await db.execute(
                select(UserMemoryRow).where(UserMemoryRow.user_id.in_(user_ids))
            )
            rows = result.scalars().all()
            return {row.user_id: self._row_to_model(row) for row in rows}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def save(self, memory: UserMemory) -> bool:
        """
        Upsert a UserMemory record.
        Uses PostgreSQL ON CONFLICT DO UPDATE for atomic upsert.
        """
        memory.touch()
        blob = memory.model_dump(mode="json")
        stmt = (
            pg_insert(UserMemoryRow)
            .values(
                user_id=memory.user_id,
                memory_blob=blob,
                total_sessions=memory.total_sessions,
                total_messages=memory.total_messages,
                language=memory.preferences.language,
                created_at=memory.created_at,
                updated_at=memory.updated_at,
            )
            .on_conflict_do_update(
                index_elements=["user_id"],
                set_={
                    "memory_blob": blob,
                    "total_sessions": memory.total_sessions,
                    "total_messages": memory.total_messages,
                    "language": memory.preferences.language,
                    "updated_at": datetime.now(timezone.utc),
                },
            )
        )
        try:
            async with DatabaseManager.get_session() as db:
                await db.execute(stmt)
                await db.commit()
            logger.debug("UserMemory saved for %s", memory.user_id)
            return True
        except Exception as exc:
            logger.error("UserProfile.save failed for %s: %s", memory.user_id, exc)
            return False

    async def update_preferences(
        self, user_id: str, preferences: UserPreferences
    ) -> bool:
        """Partially update preferences without loading the full blob."""
        mem = await self.get(user_id)
        if mem is None:
            logger.warning("update_preferences: user %s not found", user_id)
            return False
        mem.preferences = preferences
        return await self.save(mem)

    async def delete(self, user_id: str) -> bool:
        """Hard-delete a user's long-term memory."""
        try:
            async with DatabaseManager.get_session() as db:
                await db.execute(
                    delete(UserMemoryRow).where(UserMemoryRow.user_id == user_id)
                )
                await db.commit()
            logger.info("UserMemory deleted for %s", user_id)
            return True
        except Exception as exc:
            logger.error("UserProfile.delete failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_model(row: UserMemoryRow) -> UserMemory:
        blob = row.memory_blob or {}
        # Ensure promoted columns are in sync
        blob["user_id"] = row.user_id
        blob["total_sessions"] = row.total_sessions
        blob["total_messages"] = row.total_messages
        return UserMemory.model_validate(blob)
