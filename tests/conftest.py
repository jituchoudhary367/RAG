"""
Shared pytest fixtures and configuration.
"""
from __future__ import annotations

import asyncio
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture(scope="session")
def event_loop():
    """Session-scoped event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_pdf_path() -> Path:
    """Return a path to a sample PDF test fixture."""
    return Path(__file__).parent / "fixtures" / "sample.pdf"


@pytest.fixture
def sample_docx_path() -> Path:
    return Path(__file__).parent / "fixtures" / "sample.docx"


@pytest.fixture
def sample_md_path(tmp_path) -> Path:
    md_file = tmp_path / "sample.md"
    md_file.write_text("# Test Document\n\nThis is a test section.\n\n## Section 2\n\nMore content.")
    return md_file


@pytest.fixture
def sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "chunk_001",
            "doc_id": "doc_123",
            "section": "Leave Policy",
            "chunk_text": "Employees are entitled to 20 days of paid leave annually.",
            "token_count": 12,
            "parent_doc": "Policy.pdf",
            "metadata": {"author": "HR", "version": "v3"},
        },
        {
            "chunk_id": "chunk_002",
            "doc_id": "doc_123",
            "section": "Remote Work",
            "chunk_text": "Remote work is allowed up to 3 days per week with manager approval.",
            "token_count": 14,
            "parent_doc": "Policy.pdf",
            "metadata": {"author": "HR", "version": "v3"},
        },
    ]


@pytest.fixture
def mock_redis():
    redis = AsyncMock()
    redis.get.return_value = None
    redis.set.return_value = True
    redis.setex.return_value = True
    redis.ping.return_value = True
    return redis


@pytest.fixture
def mock_qdrant():
    client = MagicMock()
    client.search.return_value = []
    client.upsert.return_value = MagicMock(status="completed")
    return client
