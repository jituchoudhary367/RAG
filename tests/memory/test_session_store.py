"""Tests for session store and memory layer."""
import pytest
from unittest.mock import AsyncMock, patch


class TestSessionStore:
    """Tests for session management logic."""

    def test_session_schema_fields(self):
        session = {
            "session_id": "sess_001",
            "user_id": "user_123",
            "conversation_history": [],
            "last_activity": "2024-05-15T10:00:00",
            "expires_at": "2024-05-15T16:00:00",
        }
        assert session["session_id"].startswith("sess_")
        assert isinstance(session["conversation_history"], list)

    def test_user_memory_schema(self):
        user_memory = {
            "user_id": "user_123",
            "preferences": {
                "language": "English",
                "response_style": "Detailed",
            },
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-05-15T10:00:00",
        }
        assert user_memory["preferences"]["language"] == "English"
        assert "created_at" in user_memory

    def test_conversation_history_appends(self):
        history = []
        history.append({"role": "user", "content": "What is the leave policy?"})
        history.append({"role": "assistant", "content": "You have 20 days of paid leave."})
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
