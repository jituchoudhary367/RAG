"""
Reference Builder
=================
Renders a list of :class:`~citations.schemas.citation_result.Reference`
objects into human-readable bibliography sections.

Supported output formats
------------------------
  • ``plain``    – numbered plain-text list  (default)
  • ``markdown`` – GitHub-flavoured Markdown with anchor links
  • ``html``     – semantic ``<ol>`` with ``<li id="ref-N">`` anchors
  • ``json``     – machine-readable dict array
  • ``apa``      – APA 7th edition style (best-effort from available metadata)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from citations.schemas.citation_result import Reference

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Format enum
# ------------------------------------------------------------------

class BibFormat(Enum):
    PLAIN    = auto()
    MARKDOWN = auto()
    HTML     = auto()
    JSON     = auto()
    APA      = auto()


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class ReferenceBuilderConfig:
    format: BibFormat = BibFormat.PLAIN
    section_heading: str = "References"
    include_chunk_id: bool = False      # show chunk_id in bibliography (debug)
    include_url: bool = True
    numbering: bool = True              # prepend [N] to each entry


# ------------------------------------------------------------------
# Individual entry renderers
# ------------------------------------------------------------------

def _plain_entry(n: int, ref: Reference, cfg: ReferenceBuilderConfig) -> str:
    prefix = f"[{n}] " if cfg.numbering else ""
    parts = [f"{prefix}{ref.source}"]
    if ref.page:
        parts.append(f"p. {ref.page}")
    if ref.section:
        parts.append(f"§ {ref.section[:60]}")
    if ref.author:
        parts.append(f"({ref.author})")
    if cfg.include_url and ref.url:
        parts.append(f"<{ref.url}>")
    if cfg.include_chunk_id:
        parts.append(f"[chunk: {ref.chunk_id}]")
    return " | ".join(parts)


def _markdown_entry(n: int, ref: Reference, cfg: ReferenceBuilderConfig) -> str:
    anchor = f'<a id="ref-{n}"></a>'
    label = f"**[{n}]**" if cfg.numbering else f"**{ref.source}**"
    page_str = f", p. {ref.page}" if ref.page else ""
    sec_str = f", § {ref.section[:60]}" if ref.section else ""
    author_str = f" ({ref.author})" if ref.author else ""
    url_part = f" – [{ref.url}]({ref.url})" if (cfg.include_url and ref.url) else ""
    return f"{anchor}{label} {ref.source}{page_str}{sec_str}{author_str}{url_part}"


def _html_entry(n: int, ref: Reference, cfg: ReferenceBuilderConfig) -> str:
    import html as _h
    source = _h.escape(ref.source)
    label = f"[{n}] " if cfg.numbering else ""
    page_str = f", p. {ref.page}" if ref.page else ""
    sec_str = f", § {_h.escape(ref.section[:60])}" if ref.section else ""
    author_str = f" ({_h.escape(ref.author)})" if ref.author else ""
    url_part = (
        f' – <a href="{_h.escape(ref.url)}" target="_blank">{_h.escape(ref.url)}</a>'
        if (cfg.include_url and ref.url) else ""
    )
    return (
        f'  <li id="ref-{n}">'
        f"{label}<strong>{source}</strong>{page_str}{sec_str}{author_str}{url_part}"
        f"</li>"
    )


def _apa_entry(n: int, ref: Reference, cfg: ReferenceBuilderConfig) -> str:
    """
    Best-effort APA 7th.  Many fields may be missing from chunk metadata
    so we build what we can.
    """
    author = ref.author or "Unknown Author"
    # Try to extract a year from created_at (float → skip if zero)
    year = ""
    if ref.accessed_at:
        import datetime
        try:
            dt = datetime.datetime.fromtimestamp(ref.accessed_at)
            year = str(dt.year)
        except Exception:
            pass
    title = ref.source
    page_str = f", p. {ref.page}" if ref.page else ""
    url_str = f" {ref.url}" if (cfg.include_url and ref.url) else ""
    prefix = f"[{n}] " if cfg.numbering else ""
    year_part = f" ({year})." if year else "."
    return f"{prefix}{author}{year_part} *{title}*{page_str}.{url_str}"


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class ReferenceBuilder:
    """
    Render a bibliography from a list of :class:`Reference` objects.

    Parameters
    ----------
    config: :class:`ReferenceBuilderConfig`
    """

    def __init__(self, config: Optional[ReferenceBuilderConfig] = None) -> None:
        self.cfg = config or ReferenceBuilderConfig()

    # ------------------------------------------------------------------
    def build(self, references: list[Reference]) -> str:
        """
        Render all references into a formatted bibliography string.

        Parameters
        ----------
        references: Ordered list of :class:`Reference` objects.

        Returns
        -------
        str – the full bibliography section (heading included).
        """
        if not references:
            return ""

        cfg = self.cfg
        fmt = cfg.format

        if fmt == BibFormat.JSON:
            return self._build_json(references)
        if fmt == BibFormat.HTML:
            return self._build_html(references)

        entries = []
        for n, ref in enumerate(references, start=1):
            if fmt == BibFormat.MARKDOWN:
                entries.append(_markdown_entry(n, ref, cfg))
            elif fmt == BibFormat.APA:
                entries.append(_apa_entry(n, ref, cfg))
            else:  # PLAIN
                entries.append(_plain_entry(n, ref, cfg))

        heading = self._heading(fmt)
        separator = "\n\n" if fmt == BibFormat.MARKDOWN else "\n"
        body = separator.join(entries)
        return f"{heading}\n{body}" if heading else body

    # ------------------------------------------------------------------
    def build_compact(self, references: list[Reference]) -> str:
        """
        One-line compact list: ``[1] Source p.N  [2] Source2 p.M  …``
        Useful for LLM prompt footers where space is limited.
        """
        parts = []
        for n, ref in enumerate(references, start=1):
            label = ref.label
            parts.append(f"[{n}] {label}")
        return "  ".join(parts)

    # ------------------------------------------------------------------
    def _heading(self, fmt: BibFormat) -> str:
        h = self.cfg.section_heading
        if not h:
            return ""
        if fmt == BibFormat.MARKDOWN:
            return f"## {h}"
        if fmt == BibFormat.HTML:
            return f"<h2>{h}</h2>"
        return h

    def _build_json(self, references: list[Reference]) -> str:
        data = [ref.to_dict() for ref in references]
        return json.dumps(data, indent=2, default=str)

    def _build_html(self, references: list[Reference]) -> str:
        cfg = self.cfg
        heading_html = f"<h2>{cfg.section_heading}</h2>" if cfg.section_heading else ""
        items = "\n".join(_html_entry(n, ref, cfg) for n, ref in enumerate(references, 1))
        return f"{heading_html}\n<ol>\n{items}\n</ol>"
