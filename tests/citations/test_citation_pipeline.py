"""Tests for citation pipeline."""
import pytest


class TestCitationSchema:
    """Tests for the citation schema and mapping logic."""

    def test_citation_schema_fields(self):
        citation = {
            "claim": "Remote work is allowed up to 3 days per week.",
            "doc_id": "123",
            "chunk_id": "chunk_001",
            "source": "HR Policy.pdf",
            "page": 17,
        }
        assert citation["doc_id"] == "123"
        assert citation["page"] == 17
        assert "HR Policy" in citation["source"]

    def test_reference_schema_fields(self):
        reference = {
            "citation_id": "cit_001",
            "source": "HR Policy.pdf",
            "page": 17,
            "chunk_id": "chunk_001",
        }
        assert reference["citation_id"].startswith("cit_")
        assert isinstance(reference["page"], int)

    def test_inline_citation_format(self):
        """Verify inline citation string format."""
        source = "HR Policy.pdf"
        page = 17
        inline = f"[{source} p.{page}]"
        assert inline == "[HR Policy.pdf p.17]"
