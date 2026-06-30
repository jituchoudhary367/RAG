"""
Pydantic schemas for in-session (short-term) memory.
Active sessions live in Redis; completed sessions are archived to PostgreSQL.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    IDLE = "idle"
    EXPIRED = "expired"
    ARCHIVED = "archived"


class ConversationTurn(BaseModel):
    """A single message exchange within a session."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    token_count: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be blank")
        return v

    model_config = {"use_enum_values": True}


class SessionContext(BaseModel):
    """
    Lightweight context injected at the start of each LLM call.
    Built by the ContextBuilder from session + long-term memory.
    """

    system_prompt: str = ""
    injected_facts: list[str] = Field(default_factory=list)
    recent_turns: list[ConversationTurn] = Field(default_factory=list)
    user_preferences_summary: str = ""
    token_budget_used: int = 0


class SessionMemory(BaseModel):
    """
    Full session record for a single user session.
    Stored as msgpack in Redis while active; written to PostgreSQL on expiry/archive.
    """

    session_id: str = Field(default_factory=lambda: f"sess_{uuid4().hex[:12]}")
    user_id: str
    status: SessionStatus = SessionStatus.ACTIVE
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    context_window: list[ConversationTurn] = Field(
        default_factory=list,
        description="Sliding window of recent turns sent to the LLM",
    )
    active_topic: Optional[str] = None
    session_facts: list[str] = Field(
        default_factory=list,
        description="Facts extracted from this session (pending long-term write)",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_activity: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None
    ttl_seconds: int = Field(default=3600, ge=60)
    message_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def derive_expiry(self) -> SessionMemory:
        from datetime import timedelta

        if self.expires_at is None:
            self.expires_at = self.created_at + timedelta(seconds=self.ttl_seconds)
        return self

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("user_id must not be blank")
        return v.strip()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def add_turn(self, role: MessageRole, content: str, **kwargs) -> ConversationTurn:
        turn = ConversationTurn(role=role, content=content, **kwargs)
        self.conversation_history.append(turn)
        self.message_count += 1
        self.last_activity = datetime.now(timezone.utc)
        return turn

    def slide_context_window(self, max_turns: int = 10) -> None:
        """Keep only the last *max_turns* turns in the context window."""
        self.context_window = self.conversation_history[-max_turns:]

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    def remaining_ttl(self) -> int:
        """Seconds until expiry; 0 if already expired."""
        if self.expires_at is None:
            return self.ttl_seconds
        delta = (self.expires_at - datetime.now(timezone.utc)).total_seconds()
        return max(0, int(delta))

    def mark_idle(self) -> None:
        self.status = SessionStatus.IDLE

    def mark_expired(self) -> None:
        self.status = SessionStatus.EXPIRED

    def mark_archived(self) -> None:
        self.status = SessionStatus.ARCHIVED

    model_config = {"use_enum_values": True}
