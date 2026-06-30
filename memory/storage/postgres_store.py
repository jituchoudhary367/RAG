"""
PostgreSQL persistence layer using SQLAlchemy 2.x async ORM.

Tables:
  user_memories        — serialised UserMemory JSONB blob per user
  session_archives     — archived SessionMemory records (append-only)
  conversation_turns   — normalised turn rows for analytics / retrieval
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Database URL
# ---------------------------------------------------------------------------

def _get_database_url() -> str:
    url = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/memory_db",
    )
    # Ensure async driver
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class UserMemoryRow(Base):
    """
    One row per user.  The full UserMemory Pydantic model is stored as JSONB
    in `memory_blob` so we avoid schema migrations for every new preference field.
    Hot-path fields are promoted to columns for indexing and query efficiency.
    """

    __tablename__ = "user_memories"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    memory_blob: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    total_sessions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_messages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="English", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index("ix_user_memories_updated_at", "updated_at"),
    )


class SessionArchiveRow(Base):
    """
    Immutable archive of completed / expired sessions.
    Written once; never updated.
    """

    __tablename__ = "session_archives"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    session_blob: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_activity: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    archived_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index("ix_session_archives_user_id_created", "user_id", "created_at"),
    )


class ConversationTurnRow(Base):
    """
    Normalised conversation turns for semantic search and analytics.
    Written in bulk when a session is archived.
    """

    __tablename__ = "conversation_turns"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    turn_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    extra: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)

    __table_args__ = (
        Index("ix_conversation_turns_user_session", "user_id", "session_id"),
        Index("ix_conversation_turns_timestamp", "timestamp"),
    )


# ---------------------------------------------------------------------------
# Engine + Session factory
# ---------------------------------------------------------------------------

class DatabaseManager:
    """
    Owns the async SQLAlchemy engine and session factory.
    Call `initialize()` once at application startup.
    """

    _engine: Optional[AsyncEngine] = None
    _session_factory: Optional[async_sessionmaker[AsyncSession]] = None

    @classmethod
    async def initialize(
        cls,
        database_url: Optional[str] = None,
        *,
        pool_size: int = 10,
        max_overflow: int = 20,
        pool_pre_ping: bool = True,
        echo: bool = False,
    ) -> None:
        url = database_url or _get_database_url()
        cls._engine = create_async_engine(
            url,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_pre_ping=pool_pre_ping,
            echo=echo,
            json_serializer=lambda obj: __import__("json").dumps(obj, default=str),
        )
        cls._session_factory = async_sessionmaker(
            cls._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        logger.info("DatabaseManager initialised: %s", url.split("@")[-1])

    @classmethod
    async def create_tables(cls) -> None:
        """Create all tables (idempotent — safe to call on every boot)."""
        if cls._engine is None:
            raise RuntimeError("DatabaseManager not initialised")
        async with cls._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables created / verified")

    @classmethod
    async def close(cls) -> None:
        if cls._engine:
            await cls._engine.dispose()
            cls._engine = None
            cls._session_factory = None
        logger.info("DatabaseManager closed")

    @classmethod
    def get_session(cls) -> AsyncSession:
        if cls._session_factory is None:
            raise RuntimeError("DatabaseManager not initialised")
        return cls._session_factory()

    @classmethod
    def session_factory(cls) -> async_sessionmaker[AsyncSession]:
        if cls._session_factory is None:
            raise RuntimeError("DatabaseManager not initialised")
        return cls._session_factory

    @classmethod
    async def health_check(cls) -> dict:
        if cls._engine is None:
            return {"status": "unhealthy", "error": "engine not initialised"}
        try:
            async with cls._engine.connect() as conn:
                result = await conn.execute(text("SELECT 1"))
                result.fetchone()
            pool = cls._engine.pool
            return {
                "status": "healthy",
                "pool_size": pool.size(),
                "checked_out": pool.checkedout(),
                "overflow": pool.overflow(),
            }
        except Exception as exc:
            return {"status": "unhealthy", "error": str(exc)}
