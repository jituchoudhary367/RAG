"""
Confluence Loader — fetches pages from Atlassian Confluence via REST API.
Supports Cloud and Server/Data Center instances.
"""
from __future__ import annotations

import hashlib
from typing import Any

import httpx
from bs4 import BeautifulSoup

from ingestion.schemas.document import (
    DocumentMetadata,
    DocumentType,
    UnifiedDocument,
)


class ConfluenceLoader:
    """
    Loads Confluence pages via the Confluence REST API v2.

    Usage:
        loader = ConfluenceLoader(
            base_url="https://your-domain.atlassian.net",
            username="email@domain.com",
            api_token="your-api-token",
        )
        doc = loader.load_page(page_id="123456")
        docs = loader.load_space(space_key="HR")
    """

    def __init__(self, base_url: str, username: str, api_token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth = (username, api_token)
        self.client = httpx.Client(auth=self.auth, timeout=30)

    def load_page(self, page_id: str, metadata: dict | None = None) -> UnifiedDocument:
        """Fetch a single Confluence page by ID."""
        url = f"{self.base_url}/wiki/rest/api/content/{page_id}"
        params = {"expand": "body.storage,version,space,ancestors,metadata.labels"}

        response = self.client.get(url, params=params)
        response.raise_for_status()
        page_data = response.json()

        return self._parse_page(page_data, metadata)

    def load_space(self, space_key: str, limit: int = 50) -> list[UnifiedDocument]:
        """Fetch all pages from a Confluence space."""
        url = f"{self.base_url}/wiki/rest/api/content"
        params = {"spaceKey": space_key, "expand": "body.storage,version", "limit": limit}

        response = self.client.get(url, params=params)
        response.raise_for_status()
        results = response.json().get("results", [])

        return [self._parse_page(page) for page in results]

    def _parse_page(self, page_data: dict[str, Any], extra_meta: dict | None = None) -> UnifiedDocument:
        html_body = page_data.get("body", {}).get("storage", {}).get("value", "")
        soup = BeautifulSoup(html_body, "html.parser")
        raw_text = soup.get_text(separator="\n", strip=True)

        sections = self._extract_sections(soup)
        checksum = hashlib.sha256(raw_text.encode()).hexdigest()

        labels = [
            label.get("name", "")
            for label in page_data.get("metadata", {}).get("labels", {}).get("results", [])
        ]

        doc_meta = DocumentMetadata(
            title=page_data.get("title", ""),
            version=str(page_data.get("version", {}).get("number", 1)),
            author=page_data.get("version", {}).get("by", {}).get("displayName", ""),
            source_url=f"{self.base_url}/wiki{page_data.get('_links', {}).get('webui', '')}",
            workspace=page_data.get("space", {}).get("name", "confluence"),
            tags=labels,
            extra={"page_id": page_data.get("id"), "space_key": page_data.get("space", {}).get("key")},
            **(extra_meta or {}),
        )

        return UnifiedDocument(
            doc_type=DocumentType.CONFLUENCE,
            raw_text=raw_text,
            sections=sections,
            metadata=doc_meta,
            checksum=checksum,
        )

    def _extract_sections(self, soup: BeautifulSoup) -> list[dict]:
        sections = []
        for heading in soup.find_all(["h1", "h2", "h3", "h4"]):
            level = int(heading.name[1])
            content_parts = []
            for sibling in heading.next_siblings:
                # pyrefly: ignore [missing-attribute]
                if sibling.name in ["h1", "h2", "h3", "h4"]:
                    break
                if hasattr(sibling, "get_text"):
                    content_parts.append(sibling.get_text(strip=True))
            sections.append({
                "heading": heading.get_text(strip=True),
                "level": level,
                "content": "\n".join(content_parts),
            })
        return sections

    def close(self) -> None:
        self.client.close()
