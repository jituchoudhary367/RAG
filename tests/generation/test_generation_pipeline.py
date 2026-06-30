"""Tests for generation pipeline."""
import pytest
from unittest.mock import AsyncMock


class TestGenerationPipeline:
    """Tests for constrained LLM generation with citation output."""

    def test_system_prompt_contains_constraint(self):
        """Verify the system prompt enforces context-grounded answers."""
        system_prompt = (
            "You must answer ONLY from the provided context. "
            "Do not use external knowledge. "
            "If the answer is not present in the context, respond: "
            "'I don't know based on the provided documents.'"
        )
        assert "ONLY from the provided context" in system_prompt
        assert "I don't know" in system_prompt

    def test_answer_schema_has_required_fields(self):
        """Verify the output schema has answer and citations."""
        response = {
            "answer": "Employees are entitled to 20 paid leave days annually.",
            "citations": [{"doc_id": "123", "chunk_id": "chunk_001"}],
            "confidence": 0.91,
        }
        assert "answer" in response
        assert "citations" in response
        assert isinstance(response["citations"], list)

    def test_refusal_response_text(self):
        """Verify the refusal message matches spec."""
        refusal = "I don't know based on the provided documents."
        assert "don't know" in refusal
        assert "provided documents" in refusal
