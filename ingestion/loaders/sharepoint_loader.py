"""
SharePoint Loader — fetches documents from Microsoft SharePoint via Microsoft Graph API.
Supports Sites, Document Libraries, and individual file downloads.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Any

import httpx

from ingestion.schemas.document import (
    DocumentMetadata,
    DocumentType,
    UnifiedDocument,
)


class SharePointLoader:
    """
    Loads documents from SharePoint Online via Microsoft Graph API.

    Usage:
        loader = SharePointLoader(
            tenant_id="your-tenant-id",
            client_id="your-client-id",
            client_secret="your-client-secret",
        )
        docs = loader.load_site_documents(site_id="site-id", drive_id="drive-id")
    """

    GRAPH_BASE = "https://graph.microsoft.com/v1.0"
    TOKEN_URL = "https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"

    def __init__(self, tenant_id: str, client_id: str, client_secret: str) -> None:
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret
        self._access_token: str | None = None
        self.client = httpx.Client(timeout=60)

    def _get_access_token(self) -> str:
        if self._access_token:
            return self._access_token

        url = self.TOKEN_URL.format(tenant_id=self.tenant_id)
        data = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "scope": "https://graph.microsoft.com/.default",
        }
        response = self.client.post(url, data=data)
        response.raise_for_status()
        self._access_token = response.json()["access_token"]
        return self._access_token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._get_access_token()}"}

    def list_site_files(self, site_id: str, drive_id: str) -> list[dict[str, Any]]:
        """List all files in a SharePoint drive."""
        url = f"{self.GRAPH_BASE}/sites/{site_id}/drives/{drive_id}/root/children"
        response = self.client.get(url, headers=self._headers())
        response.raise_for_status()
        return response.json().get("value", [])

    def load_file(self, site_id: str, drive_id: str, item_id: str,
                  metadata: dict | None = None) -> UnifiedDocument:
        """Download and parse a single SharePoint file."""
        # Get file metadata
        meta_url = f"{self.GRAPH_BASE}/sites/{site_id}/drives/{drive_id}/items/{item_id}"
        meta_resp = self.client.get(meta_url, headers=self._headers())
        meta_resp.raise_for_status()
        file_meta = meta_resp.json()

        # Download content
        dl_url = file_meta.get("@microsoft.graph.downloadUrl", "")
        content_resp = self.client.get(dl_url)
        content_resp.raise_for_status()
        file_bytes = content_resp.content

        raw_text = self._extract_text(file_bytes, file_meta.get("name", ""))
        checksum = hashlib.sha256(file_bytes).hexdigest()

        doc_meta = DocumentMetadata(
            title=file_meta.get("name", ""),
            author=file_meta.get("createdBy", {}).get("user", {}).get("displayName", ""),
            source_url=file_meta.get("webUrl", ""),
            file_size_bytes=file_meta.get("size", 0),
            workspace="sharepoint",
            extra={
                "item_id": item_id,
                "site_id": site_id,
                "drive_id": drive_id,
                "etag": file_meta.get("eTag", ""),
            },
            **(metadata or {}),
        )

        return UnifiedDocument(
            doc_type=DocumentType.SHAREPOINT,
            raw_text=raw_text,
            metadata=doc_meta,
            checksum=checksum,
        )

    def _extract_text(self, content: bytes, filename: str) -> str:
        """Route extraction based on file extension."""
        name_lower = filename.lower()
        if name_lower.endswith(".txt") or name_lower.endswith(".md"):
            return content.decode("utf-8", errors="replace")
        if name_lower.endswith(".pdf"):
            try:
                import pdfplumber
                with pdfplumber.open(BytesIO(content)) as pdf:
                    return "\n".join(page.extract_text() or "" for page in pdf.pages)
            except Exception:
                return ""
        if name_lower.endswith(".docx"):
            try:
                from docx import Document
                doc = Document(BytesIO(content))
                return "\n".join(para.text for para in doc.paragraphs)
            except Exception:
                return ""
        return content.decode("utf-8", errors="replace")

    def close(self) -> None:
        self.client.close()
