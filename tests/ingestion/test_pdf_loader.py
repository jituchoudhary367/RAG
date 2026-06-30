"""Tests for the Markdown loader."""
import pytest
from pathlib import Path
from ingestion.loaders.markdown_loader import MarkdownLoader
from ingestion.schemas.document import DocumentType


class TestMarkdownLoader:
    def setup_method(self):
        self.loader = MarkdownLoader()

    def test_load_simple_markdown(self, tmp_path):
        md_file = tmp_path / "test.md"
        md_file.write_text("# Title\n\nContent here.\n\n## Section 2\n\nMore text.")
        doc = self.loader.load(md_file)
        assert doc.doc_type == DocumentType.MARKDOWN
        assert "Title" in doc.raw_text
        assert len(doc.sections) == 2
        assert doc.sections[0]["heading"] == "Title"
        assert doc.sections[0]["level"] == 1

    def test_load_sets_checksum(self, tmp_path):
        md_file = tmp_path / "check.md"
        md_file.write_text("Hello world")
        doc = self.loader.load(md_file)
        assert len(doc.checksum) == 64  # sha256 hex digest

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            self.loader.load("/nonexistent/path/doc.md")

    def test_metadata_title_from_filename(self, tmp_path):
        md_file = tmp_path / "my_document.md"
        md_file.write_text("# Hello")
        doc = self.loader.load(md_file)
        assert doc.metadata.title == "my_document"
