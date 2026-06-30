"""
Text Normaliser for RAG Ingestion Pipeline
==========================================
Cleans and standardises text extracted by the loaders before it is
chunked, embedded, or stored.

Transformations (all configurable):
  • Unicode normalisation (NFC / NFKC)
  • Control-character removal
  • Whitespace normalisation (tabs, non-breaking spaces, runs of blanks)
  • Smart-quote / ligature replacement
  • URL stripping or masking
  • Email address stripping or masking
  • Optional lower-casing
  • Language detection + filtering (requires langdetect)
  • Sentence-boundary preservation
  • Configurable max-length truncation with word-boundary awareness
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from langdetect import detect as _langdetect_detect
    from langdetect.lang_detect_exception import LangDetectException
    _LANGDETECT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LANGDETECT_AVAILABLE = False

# ------------------------------------------------------------------
# Compiled regexes
# ------------------------------------------------------------------
_RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_WHITESPACE_RUN = re.compile(r"[ \t\u00a0\u200b\ufeff]+")
_RE_BLANK_LINE_RUN = re.compile(r"\n{3,}")
_RE_URL = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+"
    r"|ftp://[^\s<>\"']+",
    re.IGNORECASE,
)
_RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

# Smart quotes and typographic replacements
_TYPOGRAPHIC_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[\u2018\u2019\u02bc]"), "'"),      # curly single quotes
    (re.compile(r"[\u201c\u201d]"), '"'),             # curly double quotes
    (re.compile(r"[\u2013\u2014]"), "-"),             # en/em dash
    (re.compile(r"\u2026"), "..."),                   # ellipsis
    (re.compile(r"\ufb01"), "fi"),                    # fi ligature
    (re.compile(r"\ufb02"), "fl"),                    # fl ligature
    (re.compile(r"[\u00ae\u00a9\u2122]"), ""),        # ® © ™  (noise in body text)
    (re.compile(r"\u00b7"), "."),                     # middle dot
]


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

@dataclass
class NormaliserConfig:
    unicode_form: str = "NFKC"          # "NFC" | "NFKD" | "NFKC" | None
    remove_control_chars: bool = True
    normalise_whitespace: bool = True
    replace_typographic: bool = True
    lowercase: bool = False
    strip_urls: bool = False            # remove URLs entirely
    mask_urls: bool = False             # replace with [URL]
    strip_emails: bool = False
    mask_emails: bool = False           # replace with [EMAIL]
    max_length: Optional[int] = None    # hard character cap (word-boundary aware)
    allowed_languages: list[str] = field(default_factory=list)
    # e.g. ["en", "fr"] – empty list means all languages pass


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class TextNormaliser:
    """
    Apply a configurable chain of text transformations.

    Usage
    -----
    ::

        config = NormaliserConfig(strip_urls=True, max_length=10_000)
        normaliser = TextNormaliser(config)
        clean = normaliser.normalise(raw_text)
    """

    def __init__(self, config: Optional[NormaliserConfig] = None) -> None:
        self.config = config or NormaliserConfig()

    # ------------------------------------------------------------------
    def normalise(self, text: str) -> str:
        """
        Run the full normalisation pipeline and return cleaned text.

        Returns empty string if language filtering rejects the document.
        Raises nothing – errors are logged and the step is skipped.
        """
        if not text:
            return text

        cfg = self.config

        # 1. Unicode normalisation
        if cfg.unicode_form:
            text = self._unicode_normalise(text, cfg.unicode_form)

        # 2. Control character removal
        if cfg.remove_control_chars:
            text = _RE_CTRL.sub("", text)

        # 3. Typographic replacements
        if cfg.replace_typographic:
            text = self._replace_typographic(text)

        # 4. URL handling
        if cfg.strip_urls:
            text = _RE_URL.sub("", text)
        elif cfg.mask_urls:
            text = _RE_URL.sub("[URL]", text)

        # 5. Email handling
        if cfg.strip_emails:
            text = _RE_EMAIL.sub("", text)
        elif cfg.mask_emails:
            text = _RE_EMAIL.sub("[EMAIL]", text)

        # 6. Whitespace normalisation
        if cfg.normalise_whitespace:
            text = self._normalise_whitespace(text)

        # 7. Lower-case
        if cfg.lowercase:
            text = text.lower()

        # 8. Language filter
        if cfg.allowed_languages:
            text = self._filter_language(text, cfg.allowed_languages)
            if text is None:
                return ""

        # 9. Length cap
        if cfg.max_length and len(text) > cfg.max_length:
            text = self._truncate(text, cfg.max_length)

        return text

    # ------------------------------------------------------------------
    # Batch convenience
    # ------------------------------------------------------------------

    def normalise_batch(self, texts: list[str]) -> list[str]:
        return [self.normalise(t) for t in texts]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _unicode_normalise(text: str, form: str) -> str:
        try:
            return unicodedata.normalize(form, text)
        except Exception as exc:
            logger.warning("Unicode normalisation failed: %s", exc)
            return text

    @staticmethod
    def _replace_typographic(text: str) -> str:
        for pattern, replacement in _TYPOGRAPHIC_MAP:
            text = pattern.sub(replacement, text)
        return text

    @staticmethod
    def _normalise_whitespace(text: str) -> str:
        # Replace tabs and non-breaking spaces with regular space
        text = _RE_WHITESPACE_RUN.sub(" ", text)
        # Strip trailing space from each line
        lines = [line.rstrip(" ") for line in text.splitlines()]
        text = "\n".join(lines)
        # Collapse 3+ blank lines to 2
        text = _RE_BLANK_LINE_RUN.sub("\n\n", text)
        return text.strip()

    @staticmethod
    def _truncate(text: str, max_length: int) -> str:
        """Truncate at a word boundary closest to max_length."""
        if len(text) <= max_length:
            return text
        # Find last space before the cap
        cut = text.rfind(" ", 0, max_length)
        if cut == -1:
            cut = max_length
        return text[:cut].rstrip()

    @staticmethod
    def _filter_language(text: str, allowed: list[str]) -> Optional[str]:
        if not _LANGDETECT_AVAILABLE:
            logger.debug("langdetect not installed – skipping language filter.")
            return text
        sample = text[:3000]   # langdetect works on a short sample
        try:
            lang = _langdetect_detect(sample)
            if lang not in allowed:
                logger.info("Document rejected by language filter (detected: %s).", lang)
                return None
            return text
        except LangDetectException as exc:
            logger.warning("Language detection failed: %s – document passes through.", exc)
            return text


# ------------------------------------------------------------------
# Module-level convenience function
# ------------------------------------------------------------------

def normalise(text: str, config: Optional[NormaliserConfig] = None) -> str:
    """One-shot normalisation with optional config override."""
    return TextNormaliser(config).normalise(text)
