"""
Database manager — unified lifecycle controller for the PostgreSQL
(long-term memory) and Redis (session memory) backends.

Designed for use as an application-level singleton wired into FastAPI lifespan.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import redis.asyncio as aioredis
from redis.asyncio import Redis

from memory.storage.postgres_store import DatabaseManager as PGManager
from memory.storage.redis_store import RedisSessionStore

logger = logging.getLogger(__name__)


class StorageManager:
    """
    Owns and exposes the two storage backends.

    Attributes:
        pg      — PostgreSQL DatabaseManager (tables, engine, sessions)
        session_store — RedisSessionStore built on top of the Redis client
    """

    def __init__(self) -> None:
        self._redis_client: Optional[Redis] = None
        self._session_store: Optional[RedisSessionStore] = None
        self._started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(
        self,
        database_url: Optional[str] = None,
        redis_url: Optional[str] = None,
        *,
        create_tables: bool = True,
        pg_pool_size: int = 10,
        pg_max_overflow: int = 20,
        redis_max_connections: int = 50,
    ) -> None:
        if self._started:
            return

        # --- PostgreSQL ---
        await PGManager.initialize(
            database_url=database_url,
            pool_size=pg_pool_size,
            max_overflow=pg_max_overflow,
            pool_pre_ping=True,
        )
        if create_tables:
            await PGManager.create_tables()

        # --- Redis ---
        r_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self._redis_client = aioredis.from_url(
            r_url,
            max_connections=redis_max_connections,
            decode_responses=False,  # raw bytes for msgpack
            socket_timeout=5.0,
            socket_connect_timeout=3.0,
            retry_on_timeout=True,
        )
        await self._redis_client.ping()
        self._session_store = RedisSessionStore(self._redis_client)

        self._started = True
        logger.info("StorageManager started (PG + Redis)")

    async def stop(self) -> None:
        await PGManager.close()
        if self._redis_client:
            await self._redis_client.aclose()
            self._redis_client = None
        self._started = False
        logger.info("StorageManager stopped")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def pg(self) -> type[PGManager]:
        if not self._started:
            raise RuntimeError("StorageManager not started")
        return PGManager

    @property
    def session_store(self) -> RedisSessionStore:
        if self._session_store is None:
            raise RuntimeError("StorageManager not started")
        return self._session_store

    @property
    def redis(self) -> Redis:
        if self._redis_client is None:
            raise RuntimeError("StorageManager not started")
        return self._redis_client

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    async def health(self) -> dict:
        pg_health = await PGManager.health_check()
        try:
            await self._redis_client.ping()
            redis_status = "healthy"
        except Exception as exc:
            redis_status = f"unhealthy: {exc}"
        return {
            "postgres": pg_health,
            "redis": {"status": redis_status},
        }


# ---------------------------------------------------------------------------
# FastAPI lifespan helper
# ---------------------------------------------------------------------------

@asynccontextmanager
async def storage_lifespan(manager: StorageManager) -> AsyncIterator[None]:
    """
    Usage:
        storage = StorageManager()

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            async with storage_lifespan(storage):
                yield

        app = FastAPI(lifespan=lifespan)
    """
    await manager.start()
    try:
        yield
    finally:
        await manager.stop()


# Module-level singleton
storage_manager = StorageManager()
