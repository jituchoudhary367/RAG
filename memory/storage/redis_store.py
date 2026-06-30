"""
Redis session store — CRUD for active SessionMemory objects.

Keys:
  session:{session_id}       → msgpack-encoded SessionMemory
  user_sessions:{user_id}    → Redis Set of active session IDs for a user

Serialization: msgpack (compact, fast, handles bytes).
"""

from __future__ import annotations

import logging
from typing import Optional

import msgpack
from redis.asyncio import Redis
from redis.exceptions import RedisError

from memory.schemas.session_memory import SessionMemory

logger = logging.getLogger(__name__)

_SESSION_PREFIX = "session"
_USER_SESSIONS_PREFIX = "user_sessions"


def _session_key(session_id: str) -> str:
    return f"{_SESSION_PREFIX}:{session_id}"


def _user_sessions_key(user_id: str) -> str:
    return f"{_USER_SESSIONS_PREFIX}:{user_id}"


def _serialize(session: SessionMemory) -> bytes:
    data = session.model_dump(mode="json")
    return msgpack.packb(data, use_bin_type=True)


def _deserialize(raw: bytes) -> SessionMemory:
    data = msgpack.unpackb(raw, raw=False)
    return SessionMemory.model_validate(data)


class RedisSessionStore:
    """
    Async Redis store for active sessions.

    All methods are exception-safe: RedisError is caught, logged,
    and a safe default returned so the caller never crashes on
    a Redis outage.

    Usage:
        store = RedisSessionStore(redis_client)
        session = SessionMemory(user_id="u1")
        await store.save(session)
        loaded = await store.load(session.session_id)
    """

    def __init__(self, redis: Redis) -> None:
        self._r = redis

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def save(self, session: SessionMemory) -> bool:
        """Persist (or overwrite) a session.  Returns True on success."""
        key = _session_key(session.session_id)
        ttl = session.remaining_ttl()
        if ttl <= 0:
            logger.warning("Refusing to save already-expired session %s", session.session_id)
            return False
        try:
            payload = _serialize(session)
            async with self._r.pipeline(transaction=True) as pipe:
                pipe.setex(key, ttl, payload)
                pipe.sadd(_user_sessions_key(session.user_id), session.session_id)
                pipe.expire(_user_sessions_key(session.user_id), ttl)
                await pipe.execute()
            logger.debug("Session saved: %s ttl=%ds", session.session_id, ttl)
            return True
        except RedisError as exc:
            logger.error("RedisSessionStore.save failed: %s", exc)
            return False

    async def load(self, session_id: str) -> Optional[SessionMemory]:
        """Load a session by ID.  Returns None on miss or error."""
        key = _session_key(session_id)
        try:
            raw = await self._r.get(key)
            if raw is None:
                logger.debug("Session miss: %s", session_id)
                return None
            session = _deserialize(raw)
            if session.is_expired():
                await self.delete(session_id)
                return None
            return session
        except RedisError as exc:
            logger.error("RedisSessionStore.load failed: %s", exc)
            return None

    async def delete(self, session_id: str, user_id: Optional[str] = None) -> bool:
        try:
            async with self._r.pipeline(transaction=False) as pipe:
                pipe.delete(_session_key(session_id))
                if user_id:
                    pipe.srem(_user_sessions_key(user_id), session_id)
                await pipe.execute()
            logger.debug("Session deleted: %s", session_id)
            return True
        except RedisError as exc:
            logger.error("RedisSessionStore.delete failed: %s", exc)
            return False

    async def exists(self, session_id: str) -> bool:
        try:
            return bool(await self._r.exists(_session_key(session_id)))
        except RedisError:
            return False

    # ------------------------------------------------------------------
    # TTL management
    # ------------------------------------------------------------------

    async def refresh_ttl(self, session: SessionMemory) -> bool:
        """Re-serialise and reset TTL — call after every user turn."""
        return await self.save(session)

    async def get_ttl(self, session_id: str) -> int:
        """Remaining TTL in seconds; -2 if key missing; -1 if no expiry."""
        try:
            return await self._r.ttl(_session_key(session_id))
        except RedisError:
            return -2

    # ------------------------------------------------------------------
    # User-level queries
    # ------------------------------------------------------------------

    async def get_user_session_ids(self, user_id: str) -> list[str]:
        """All active session IDs for a user (may include expired ones)."""
        try:
            members: set[bytes] = await self._r.smembers(_user_sessions_key(user_id))
            return [m.decode() if isinstance(m, bytes) else m for m in members]
        except RedisError as exc:
            logger.error("get_user_session_ids failed: %s", exc)
            return []

    async def get_active_session(self, user_id: str) -> Optional[SessionMemory]:
        """
        Return the most recently active non-expired session for a user,
        or None if no valid session exists.
        """
        session_ids = await self.get_user_session_ids(user_id)
        candidates: list[SessionMemory] = []
        for sid in session_ids:
            session = await self.load(sid)
            if session and not session.is_expired():
                candidates.append(session)
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.last_activity)

    async def prune_expired_for_user(self, user_id: str) -> int:
        """Remove expired session IDs from the user index.  Returns count pruned."""
        session_ids = await self.get_user_session_ids(user_id)
        pruned = 0
        for sid in session_ids:
            if not await self.exists(sid):
                try:
                    await self._r.srem(_user_sessions_key(user_id), sid)
                    pruned += 1
                except RedisError:
                    pass
        return pruned
