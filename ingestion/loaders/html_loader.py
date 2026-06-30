"""
HTML / Markdown / Email / Confluence / SharePoint Loader
=========================================================
Handles:
  • Local HTML files / raw HTML strings
  • Markdown files (.md, .markdown)
  • Raw email (.eml, .msg-lite via email stdlib)
  • Confluence-exported HTML (detects Confluence meta tags)
  • SharePoint-exported HTML (detects SharePoint meta tags)

All formats are normalised to UnifiedDocument via BeautifulSoup4.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import logging
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

try:
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag
    _BS4_AVAILABLE = True
except ImportError:  # pragma: no cover
    _BS4_AVAILABLE = False
    logger.warning("beautifulsoup4 not installed – HTML loading unavailable.")

try:
    import markdown as md_lib
    _MARKDOWN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MARKDOWN_AVAILABLE = False
    logger.warning("markdown package not installed – .md files will be treated as plain text.")

# ------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".html", ".htm", ".md", ".markdown", ".eml", ".txt"}
_NOISE_TAGS = {"script", "style", "noscript", "iframe", "svg", "head"}
_INLINE_TAGS = {"a", "abbr", "acronym", "b", "bdo", "big", "br", "cite",
                "code", "dfn", "em", "i", "img", "input", "kbd", "label",
                "map", "object", "output", "q", "samp", "select", "small",
                "span", "strong", "sub", "sup", "textarea", "time", "tt", "var"}


# ------------------------------------------------------------------
# Source type detection
# ------------------------------------------------------------------

class SourceFlavour(Enum):
    HTML_GENERIC = auto()
    MARKDOWN = auto()
    EMAIL = auto()
    CONFLUENCE = auto()
    SHAREPOINT = auto()


def _detect_flavour(path: Optional[Path], raw: str) -> SourceFlavour:
    if path and path.suffix.lower() in {".md", ".markdown"}:
        return SourceFlavour.MARKDOWN
    if path and path.suffix.lower() == ".eml":
        return SourceFlavour.EMAIL
    if "confluence" in raw[:2000].lower() or 'name="confluence-' in raw[:2000].lower():
        return SourceFlavour.CONFLUENCE
    if "sharepoint" in raw[:2000].lower() or "ms.author" in raw[:2000].lower():
        return SourceFlavour.SHAREPOINT
    return SourceFlavour.HTML_GENERIC


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------

@dataclass
class LinkRef:
    text: str
    href: str


@dataclass
class UnifiedDocument:
    source_path: str          # file path or URL
    source_type: str          # "html" | "markdown" | "email" | "confluence" | "sharepoint"
    title: str
    content: str
    metadata: dict
    content_hash: str
    links: list[LinkRef] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_file(path: Path) -> str:
    """Read with UTF-8, fallback to latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")


# ------------------------------------------------------------------
# HTML → text via BeautifulSoup
# ------------------------------------------------------------------

def _extract_meta(soup: BeautifulSoup) -> dict:
    meta: dict = {}
    for tag in soup.find_all("meta"):
        name = tag.get("name") or tag.get("property") or tag.get("http-equiv")
        content = tag.get("content")
        if name and content:
            meta[str(name).lower()] = str(content)
    return meta


def _extract_links(soup: BeautifulSoup, base_url: str = "") -> list[LinkRef]:
    links = []
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if href.startswith(("javascript:", "mailto:", "#")):
            continue
        if base_url and not urlparse(href).scheme:
            href = urljoin(base_url, href)
        text = a.get_text(separator=" ", strip=True)
        links.append(LinkRef(text=text, href=href))
    return links


def _extract_headings(soup: BeautifulSoup) -> list[str]:
    headings = []
    for tag in soup.find_all(re.compile(r"^h[1-6]$")):
        text = tag.get_text(separator=" ", strip=True)
        if text:
            headings.append(text)
    return headings


def _table_to_text(table_tag: Tag) -> str:
    rows = []
    for tr in table_tag.find_all("tr"):
        cells = [td.get_text(separator=" ", strip=True)
                 for td in tr.find_all(["td", "th"])]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def _soup_to_text(soup: BeautifulSoup) -> str:
    """
    Convert BeautifulSoup tree to clean plain text preserving
    block structure and tables.
    """
    # Remove noise tags
    for noise in soup.find_all(_NOISE_TAGS):
        noise.decompose()
    # Remove HTML comments
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    lines: list[str] = []

    def _walk(node: Union[Tag, NavigableString]) -> None:
        if isinstance(node, NavigableString):
            text = str(node)
            if text.strip():
                lines.append(text)
            return

        name = node.name if node.name else ""

        if name in {"p", "div", "article", "section", "aside",
                    "blockquote", "li", "dt", "dd", "figcaption"}:
            lines.append("\n")
            for child in node.children:
                _walk(child)
            lines.append("\n")

        elif re.match(r"h[1-6]", name):
            level = int(name[1])
            lines.append("\n")
            lines.append("#" * level + " ")
            for child in node.children:
                _walk(child)
            lines.append("\n")

        elif name == "table":
            lines.append("\n")
            lines.append(_table_to_text(node))
            lines.append("\n")

        elif name == "br":
            lines.append("\n")

        elif name == "hr":
            lines.append("\n---\n")

        elif name == "pre":
            lines.append("\n```\n")
            lines.append(node.get_text())
            lines.append("\n```\n")

        elif name == "code" and node.parent and node.parent.name != "pre":
            lines.append(f"`{node.get_text()}`")

        elif name == "img":
            alt = node.get("alt", "").strip()
            if alt:
                lines.append(f"[Image: {alt}]")

        elif name in _INLINE_TAGS or not name:
            for child in node.children:
                _walk(child)
        else:
            for child in node.children:
                _walk(child)

    body = soup.body or soup
    _walk(body)

    return _clean_whitespace("".join(lines))


# ------------------------------------------------------------------
# Email parsing
# ------------------------------------------------------------------

def _parse_eml(raw: str) -> tuple[str, str, dict]:
    """
    Return (title, body_text, metadata) from a raw .eml string.
    """
    msg = email.message_from_string(raw, policy=email.policy.default)

    subject = str(msg.get("subject", "")).strip()
    sender = str(msg.get("from", "")).strip()
    recipients = str(msg.get("to", "")).strip()
    date = str(msg.get("date", "")).strip()
    message_id = str(msg.get("message-id", "")).strip()

    meta = {
        "from": sender,
        "to": recipients,
        "date": date,
        "message_id": message_id,
        "subject": subject,
    }

    # Prefer plain text body; fall back to HTML body
    body_text = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset("utf-8") or "utf-8"
                    body_text = payload.decode(charset, errors="replace")
                    break
        if not body_text:
            for part in msg.walk():
                if part.get_content_type() == "text/html":
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset("utf-8") or "utf-8"
                        html_body = payload.decode(charset, errors="replace")
                        soup = BeautifulSoup(html_body, "html.parser")
                        body_text = _soup_to_text(soup)
                        break
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset("utf-8") or "utf-8"
            body_text = payload.decode(charset, errors="replace")

    body_text = _clean_whitespace(body_text)
    title = subject or "(No Subject)"
    return title, body_text, meta


# ------------------------------------------------------------------
# Markdown parsing
# ------------------------------------------------------------------

def _parse_markdown(raw: str) -> str:
    if _MARKDOWN_AVAILABLE:
        html = md_lib.markdown(
            raw,
            extensions=["tables", "fenced_code", "toc", "meta"],
        )
        soup = BeautifulSoup(html, "html.parser")
        return _soup_to_text(soup)
    # Fallback: strip markdown syntax crudely
    text = re.sub(r"^#{1,6}\s+", "", raw, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[(.+?)\]\(.*?\)", r"\1", text)
    return _clean_whitespace(text)


# ------------------------------------------------------------------
# Confluence / SharePoint specific metadata
# ------------------------------------------------------------------

def _extract_confluence_meta(soup: BeautifulSoup, base_meta: dict) -> dict:
    space_key = soup.find("meta", {"name": "confluence-space-key"})
    page_id = soup.find("meta", {"name": "confluence-page-id"})
    return {
        **base_meta,
        "confluence_space": space_key["content"] if space_key and space_key.get("content") else "",
        "confluence_page_id": page_id["content"] if page_id and page_id.get("content") else "",
    }


def _extract_sharepoint_meta(soup: BeautifulSoup, base_meta: dict) -> dict:
    author_tag = soup.find("meta", {"name": "ms.author"})
    return {
        **base_meta,
        "sharepoint_author": author_tag["content"] if author_tag and author_tag.get("content") else "",
    }


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class HTMLLoader:
    """
    Load HTML, Markdown, Email, Confluence, or SharePoint content into
    a :class:`UnifiedDocument`.

    Parameters
    ----------
    base_url:
        Optional base URL used to resolve relative hyperlinks.
    extract_links:
        Whether to collect anchor hrefs (default True).
    """

    def __init__(
        self,
        base_url: str = "",
        extract_links: bool = True,
    ) -> None:
        self.base_url = base_url
        self.extract_links = extract_links

    # ------------------------------------------------------------------
    def load(self, path: str | Path) -> UnifiedDocument:
        """
        Load a file from disk.

        Raises
        ------
        FileNotFoundError
        ValueError  – unsupported extension
        RuntimeError – beautifulsoup4 not installed
        """
        doc_path = Path(path).resolve()
        self._validate(doc_path)
        raw = _read_file(doc_path)
        logger.info("Loading HTML/MD/EML: %s (%d bytes)", doc_path, len(raw))
        return self._parse(raw, source_path=str(doc_path), path=doc_path)

    def load_string(
        self, raw: str, source_identifier: str = "<string>"
    ) -> UnifiedDocument:
        """Parse raw HTML / Markdown / email string directly."""
        return self._parse(raw, source_path=source_identifier, path=None)

    # ------------------------------------------------------------------
    def _parse(
        self, raw: str, source_path: str, path: Optional[Path]
    ) -> UnifiedDocument:
        if not _BS4_AVAILABLE:
            raise RuntimeError(
                "beautifulsoup4 is not installed. Run: pip install beautifulsoup4"
            )

        flavour = _detect_flavour(path, raw)

        if flavour == SourceFlavour.EMAIL:
            return self._handle_email(raw, source_path, path)
        if flavour == SourceFlavour.MARKDOWN:
            return self._handle_markdown(raw, source_path, path)
        return self._handle_html(raw, source_path, path, flavour)

    # ------------------------------------------------------------------

    def _handle_email(
        self, raw: str, source_path: str, path: Optional[Path]
    ) -> UnifiedDocument:
        title, content, meta = _parse_eml(raw)
        if path:
            meta["file_name"] = path.name
            meta["file_size_bytes"] = path.stat().st_size
        return UnifiedDocument(
            source_path=source_path,
            source_type="email",
            title=title,
            content=content,
            metadata=meta,
            content_hash=_compute_hash(content),
        )

    def _handle_markdown(
        self, raw: str, source_path: str, path: Optional[Path]
    ) -> UnifiedDocument:
        content = _parse_markdown(raw)
        # Extract first H1 as title
        m = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
        title = m.group(1).strip() if m else (path.stem if path else "document")
        meta: dict = {"extraction_method": "markdown"}
        if path:
            meta["file_name"] = path.name
            meta["file_size_bytes"] = path.stat().st_size
        return UnifiedDocument(
            source_path=source_path,
            source_type="markdown",
            title=title,
            content=content,
            metadata=meta,
            content_hash=_compute_hash(content),
        )

    def _handle_html(
        self,
        raw: str,
        source_path: str,
        path: Optional[Path],
        flavour: SourceFlavour,
    ) -> UnifiedDocument:
        soup = BeautifulSoup(raw, "html.parser")

        # Title
        title_tag = soup.find("title")
        og_title = soup.find("meta", {"property": "og:title"})
        title = (
            (og_title["content"] if og_title and og_title.get("content") else None)
            or (title_tag.get_text(strip=True) if title_tag else None)
            or (path.stem if path else "document")
        )

        base_meta = _extract_meta(soup)
        if flavour == SourceFlavour.CONFLUENCE:
            meta = _extract_confluence_meta(soup, base_meta)
        elif flavour == SourceFlavour.SHAREPOINT:
            meta = _extract_sharepoint_meta(soup, base_meta)
        else:
            meta = base_meta

        if path:
            meta["file_name"] = path.name
            meta["file_size_bytes"] = path.stat().st_size

        content = _soup_to_text(soup)
        links = _extract_links(soup, self.base_url) if self.extract_links else []
        headings = _extract_headings(soup)

        source_type = {
            SourceFlavour.CONFLUENCE: "confluence",
            SourceFlavour.SHAREPOINT: "sharepoint",
        }.get(flavour, "html")

        return UnifiedDocument(
            source_path=source_path,
            source_type=source_type,
            title=str(title),
            content=content,
            metadata=meta,
            content_hash=_compute_hash(content),
            links=links,
            headings=headings,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _validate(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{path.suffix}'. "
                f"Supported: {SUPPORTED_EXTENSIONS}"
            )
