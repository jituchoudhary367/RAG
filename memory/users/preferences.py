"""
Preferences manager — typed read/write interface for user preferences
without requiring callers to load the full UserMemory blob.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from memory.schemas.user_memory import Language, ResponseStyle, UserPreferences
from memory.users.user_profile import UserProfile

logger = logging.getLogger(__name__)


class PreferencesManager:
    """
    Thin façade for managing UserPreferences independently of other
    UserMemory fields.

    Usage:
        mgr = PreferencesManager(user_profile)
        prefs = await mgr.get("user_123")
        await mgr.set_language("user_123", Language.SPANISH)
        await mgr.set_response_style("user_123", ResponseStyle.CONCISE)
        await mgr.set_custom("user_123", "theme", "dark")
    """

    def __init__(self, profile: UserProfile) -> None:
        self._profile = profile

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get(self, user_id: str) -> UserPreferences:
        """Return preferences; falls back to defaults if user not found."""
        mem = await self._profile.get(user_id)
        if mem is None:
            logger.debug("No memory for %s — returning default preferences", user_id)
            return UserPreferences()
        return mem.preferences

    async def get_field(self, user_id: str, field: str) -> Optional[Any]:
        """Return a single preference field by name."""
        prefs = await self.get(user_id)
        return getattr(prefs, field, None)

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    async def set_language(self, user_id: str, language: Language) -> bool:
        return await self._update(user_id, language=language)

    async def set_response_style(
        self, user_id: str, style: ResponseStyle
    ) -> bool:
        return await self._update(user_id, response_style=style)

    async def set_timezone(self, user_id: str, tz: str) -> bool:
        return await self._update(user_id, timezone=tz)

    async def set_citations_enabled(self, user_id: str, enabled: bool) -> bool:
        return await self._update(user_id, citations_enabled=enabled)

    async def set_max_context_turns(self, user_id: str, turns: int) -> bool:
        if not (1 <= turns <= 50):
            raise ValueError("max_context_turns must be between 1 and 50")
        return await self._update(user_id, max_context_turns=turns)

    async def set_custom(self, user_id: str, key: str, value: Any) -> bool:
        """Set an arbitrary key inside the `custom` dict."""
        prefs = await self.get(user_id)
        prefs.custom[key] = value
        return await self._save_preferences(user_id, prefs)

    async def remove_custom(self, user_id: str, key: str) -> bool:
        prefs = await self.get(user_id)
        prefs.custom.pop(key, None)
        return await self._save_preferences(user_id, prefs)

    async def reset_to_defaults(self, user_id: str) -> bool:
        """Overwrite all preferences with defaults."""
        return await self._save_preferences(user_id, UserPreferences())

    # ------------------------------------------------------------------
    # Bulk update
    # ------------------------------------------------------------------

    async def patch(self, user_id: str, updates: dict[str, Any]) -> bool:
        """
        Apply multiple preference updates at once.
        Only known fields are written; unknown keys raise ValueError.
        """
        prefs = await self.get(user_id)
        allowed = set(UserPreferences.model_fields.keys())
        unknown = set(updates.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown preference fields: {unknown}")
        updated = prefs.model_copy(update=updates)
        return await self._save_preferences(user_id, updated)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _update(self, user_id: str, **kwargs) -> bool:
        prefs = await self.get(user_id)
        updated = prefs.model_copy(update=kwargs)
        return await self._save_preferences(user_id, updated)

    async def _save_preferences(
        self, user_id: str, preferences: UserPreferences
    ) -> bool:
        mem = await self._profile.get_or_create(user_id)
        mem.preferences = preferences
        mem.touch()
        return await self._profile.save(mem)
