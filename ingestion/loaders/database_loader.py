"""
Database Loader — queries relational databases and converts rows to UnifiedDocument.
Supports PostgreSQL, MySQL, SQLite via SQLAlchemy.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import create_engine, text

from ingestion.schemas.document import (
    DocumentMetadata,
    DocumentType,
    UnifiedDocument,
)


class DatabaseLoader:
    """
    Loads documents from relational database tables via SQLAlchemy.

    Each row in the result set becomes a separate UnifiedDocument.
    The caller controls which columns map to title/text/metadata.

    Usage:
        loader = DatabaseLoader(connection_url="postgresql://user:pass@host/db")
        docs = loader.load_query(
            query="SELECT id, title, body, author FROM articles",
            text_column="body",
            title_column="title",
            id_column="id",
        )
    """

    def __init__(self, connection_url: str) -> None:
        self.engine = create_engine(connection_url, pool_pre_ping=True)

    def load_query(
        self,
        query: str,
        text_column: str,
        title_column: str = "title",
        id_column: str = "id",
        metadata_columns: list[str] | None = None,
        workspace: str = "database",
    ) -> list[UnifiedDocument]:
        """Execute SQL query and convert each row to a UnifiedDocument."""
        documents: list[UnifiedDocument] = []

        with self.engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.mappings().all()

        for row in rows:
            row_dict = dict(row)
            raw_text = str(row_dict.get(text_column, ""))
            title = str(row_dict.get(title_column, f"Row {row_dict.get(id_column, '')}"))

            extra: dict[str, Any] = {}
            if metadata_columns:
                extra = {col: row_dict.get(col) for col in metadata_columns}

            checksum = hashlib.sha256(raw_text.encode()).hexdigest()

            doc_meta = DocumentMetadata(
                title=title,
                workspace=workspace,
                extra={
                    "row_id": row_dict.get(id_column),
                    "source_query": query[:200],
                    **extra,
                },
            )

            documents.append(
                UnifiedDocument(
                    doc_type=DocumentType.DATABASE,
                    raw_text=raw_text,
                    sections=[{"heading": title, "level": 1, "content": raw_text}],
                    metadata=doc_meta,
                    checksum=checksum,
                )
            )

        return documents

    def load_table(
        self,
        table_name: str,
        text_column: str,
        title_column: str = "title",
        limit: int = 1000,
        workspace: str = "database",
    ) -> list[UnifiedDocument]:
        """Load all rows from a table (with optional limit)."""
        query = f"SELECT * FROM {table_name} LIMIT {limit}"  # noqa: S608
        return self.load_query(
            query=query,
            text_column=text_column,
            title_column=title_column,
            workspace=workspace,
        )

    def close(self) -> None:
        self.engine.dispose()
