"""
Pydantic schemas for user long-term memory.
Persisted in PostgreSQL via SQLAlchemy.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ResponseStyle(str, Enum):
    CONCISE = "concise"
    DETAILED = "detailed"
    BULLET_POINTS = "bullet_points"
    TECHNICAL = "technical"
    SIMPLE = "simple"


class Language(str, Enum):
    ENGLISH = "English"
    SPANISH = "Spanish"
    FRENCH = "French"
    GERMAN = "German"
    HINDI = "Hindi"
    CHINESE = "Chinese"
    JAPANESE = "Japanese"
    ARABIC = "Arabic"


class UserPreferences(BaseModel):
    language: Language = Language.ENGLISH
    response_style: ResponseStyle = ResponseStyle.DETAILED
    timezone: str = "UTC"
    locale: str = "en-US"
    citations_enabled: bool = True
    max_context_turns: int = Field(default=10, ge=1, le=50)
    custom: dict[str, Any] = Field(default_factory=dict)

    model_config = {"use_enum_values": True}


class TopicSummary(BaseModel):
    topic: str
    mention_count: int = 1
    last_seen: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sentiment: Optional[str] = None  # "positive" | "negative" | "neutral"


class UserFact(BaseModel):
    """A discrete fact extracted from the user's conversation history."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    fact: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_session_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None

    def is_valid(self) -> bool:
        if self.expires_at is None:
            return True
        return datetime.now(timezone.utc) < self.expires_at


class UserMemory(BaseModel):
    """
    Full long-term memory record for a single user.
    Serialised as JSONB in the `user_memories` PostgreSQL table.
    """

    user_id: str
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    facts: list[UserFact] = Field(default_factory=list)
    topic_history: list[TopicSummary] = Field(default_factory=list)
    total_sessions: int = Field(default=0, ge=0)
    total_messages: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("user_id must not be blank")
        return v.strip()

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    def upsert_fact(self, fact_text: str, **kwargs) -> UserFact:
        """Add a fact or update confidence if it already exists."""
        for existing in self.facts:
            if existing.fact.lower() == fact_text.lower():
                existing.confidence = min(1.0, existing.confidence + 0.1)
                return existing
        new_fact = UserFact(fact=fact_text, **kwargs)
        self.facts.append(new_fact)
        self.touch()
        return new_fact

    def valid_facts(self) -> list[UserFact]:
        return [f for f in self.facts if f.is_valid()]

    def increment_session(self) -> None:
        self.total_sessions += 1
        self.touch()

    def increment_messages(self, count: int = 1) -> None:
        self.total_messages += count
        self.touch()
