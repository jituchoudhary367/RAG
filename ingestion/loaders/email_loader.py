"""
Email Loader — parses .eml / .msg files and inbox connections.
Extracts subject, sender, body, and attachments.
"""
from __future__ import annotations

import email
import hashlib
from email import policy
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from ingestion.schemas.document import (
    DocumentMetadata,
    DocumentType,
    UnifiedDocument,
)


class EmailLoader:
    """Loads email files (.eml) into UnifiedDocument format."""

    def load(self, file_path: str | Path, metadata: dict | None = None) -> UnifiedDocument:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Email file not found: {file_path}")

        with open(path, "rb") as f:
            msg: EmailMessage = email.message_from_binary_file(f, policy=policy.default)

        raw_text, sections = self._extract_content(msg)
        checksum = hashlib.sha256(raw_text.encode()).hexdigest()

        doc_meta = DocumentMetadata(
            title=msg.get("Subject", "No Subject"),
            author=msg.get("From", ""),
            file_path=str(path.resolve()),
            file_size_bytes=path.stat().st_size,
            extra={
                "from": msg.get("From", ""),
                "to": msg.get("To", ""),
                "date": msg.get("Date", ""),
                "message_id": msg.get("Message-ID", ""),
            },
            **(metadata or {}),
        )

        return UnifiedDocument(
            doc_type=DocumentType.EMAIL,
            raw_text=raw_text,
            sections=sections,
            metadata=doc_meta,
            checksum=checksum,
        )

    def _extract_content(self, msg: EmailMessage) -> tuple[str, list[dict[str, Any]]]:
        body_parts: list[str] = []
        sections: list[dict] = []

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        # pyrefly: ignore [missing-attribute]
                        text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
                        body_parts.append(text)
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                # pyrefly: ignore [missing-attribute]
                text = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
                body_parts.append(text)

        full_body = "\n\n".join(body_parts)
        sections.append({"heading": "Email Body", "level": 1, "content": full_body})

        # Header section
        sections.insert(0, {
            "heading": "Email Headers",
            "level": 1,
            "content": (
                f"From: {msg.get('From', '')}\n"
                f"To: {msg.get('To', '')}\n"
                f"Subject: {msg.get('Subject', '')}\n"
                f"Date: {msg.get('Date', '')}"
            ),
        })

        raw_text = f"Subject: {msg.get('Subject', '')}\n\n{full_body}"
        return raw_text, sections
