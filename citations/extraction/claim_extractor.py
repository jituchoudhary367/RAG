"""
Claim Extractor
===============
Splits a generated answer into individual verifiable factual claims.

Strategies (in priority order)
-------------------------------
1. **LLM-based extraction** – prompt an LLM to extract discrete claims;
   most accurate for complex, multi-sentence answers.
2. **spaCy sentence segmentation** – fast, dependency-free for simple prose.
3. **NLTK sentence tokeniser** – fallback when spaCy is unavailable.
4. **Regex sentence splitter** – final fallback; no external deps.

Each strategy returns a list of :class:`~citations.schemas.citation_result.Claim`
objects with character offsets into the original answer string.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    import spacy as _spacy
    _SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SPACY_AVAILABLE = False

try:
    import nltk
    _NLTK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NLTK_AVAILABLE = False

from citations.schemas.citation_result import Claim

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

MIN_CLAIM_LENGTH = 15    # characters; shorter fragments are noise
MAX_CLAIM_LENGTH = 800   # characters; longer strings are split further

# Sentence-ending regex (fallback)
_RE_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")

# Phrases that typically introduce hedged / meta statements – not facts
_META_PHRASES = re.compile(
    r"^(in summary|to summarise|in conclusion|as mentioned|as stated|"
    r"note that|please note|it (is|should be) (noted|mentioned)|"
    r"according to the (above|following))",
    re.IGNORECASE,
)

# LLM prompt template for claim extraction
_LLM_EXTRACTION_PROMPT = """\
You are a precise fact-extraction assistant.

Given the following generated answer, extract each distinct factual claim as a
separate item.  A claim is a single verifiable assertion.  Do not merge multiple
facts into one item and do not split a single fact unnecessarily.

Rules:
- Output ONLY a valid JSON array of strings.
- Each string is one claim, verbatim from the answer.
- Exclude greetings, meta-commentary, and transition phrases.
- Preserve the original wording as closely as possible.

Answer:
{answer}

JSON array of claims:"""


# ------------------------------------------------------------------
# Extraction helpers
# ------------------------------------------------------------------

def _find_offset(answer: str, text: str, hint: int = 0) -> tuple[int, int]:
    """Return (start, end) character offsets of ``text`` in ``answer``."""
    start = answer.find(text, hint)
    if start == -1:
        # Fuzzy: find first 40 chars
        start = answer.find(text[:40], hint)
    if start == -1:
        start = hint
    return start, start + len(text)


def _filter_claims(raw_texts: list[str]) -> list[str]:
    """Remove noise: empty strings, too-short, meta phrases."""
    cleaned = []
    for t in raw_texts:
        t = t.strip().strip('"\'')
        if len(t) < MIN_CLAIM_LENGTH:
            continue
        if _META_PHRASES.match(t):
            logger.debug("Skipping meta phrase: %.60s…", t)
            continue
        cleaned.append(t)
    return cleaned


def _texts_to_claims(answer: str, texts: list[str]) -> list[Claim]:
    claims = []
    cursor = 0
    for idx, text in enumerate(texts):
        start, end = _find_offset(answer, text, cursor)
        claims.append(Claim(
            text=text,
            start_char=start,
            end_char=end,
            answer_idx=idx,
        ))
        cursor = max(cursor, end)
    return claims


# ------------------------------------------------------------------
# Strategy 1: LLM-based
# ------------------------------------------------------------------

def _extract_with_llm(
    answer: str,
    llm_fn: Callable[[str], str],
) -> list[str]:
    """Call the LLM and parse the JSON response."""
    prompt = _LLM_EXTRACTION_PROMPT.format(answer=answer)
    try:
        raw = llm_fn(prompt)
        # Strip markdown fences if the model wraps output
        raw = re.sub(r"```(?:json)?|```", "", raw).strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item]
        logger.warning("LLM returned non-list: %s", type(parsed))
    except json.JSONDecodeError as exc:
        logger.warning("LLM claim extraction returned invalid JSON: %s", exc)
    except Exception as exc:
        logger.warning("LLM claim extraction failed: %s", exc)
    return []


# ------------------------------------------------------------------
# Strategy 2: spaCy
# ------------------------------------------------------------------

_SPACY_CACHE: dict[str, Any] = {}


def _extract_with_spacy(answer: str, model: str = "en_core_web_sm") -> list[str]:
    if model not in _SPACY_CACHE:
        _SPACY_CACHE[model] = _spacy.load(model, disable=["ner", "textcat"])
    nlp = _SPACY_CACHE[model]
    doc = nlp(answer)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


# ------------------------------------------------------------------
# Strategy 3: NLTK
# ------------------------------------------------------------------

def _extract_with_nltk(answer: str) -> list[str]:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    from nltk.tokenize import sent_tokenize
    return [s.strip() for s in sent_tokenize(answer) if s.strip()]


# ------------------------------------------------------------------
# Strategy 4: Regex
# ------------------------------------------------------------------

def _extract_with_regex(answer: str) -> list[str]:
    parts = _RE_SENT_END.split(answer)
    return [p.strip() for p in parts if p.strip()]


# ------------------------------------------------------------------
# Long-claim splitter
# ------------------------------------------------------------------

def _split_long_claim(text: str) -> list[str]:
    """
    Split claims that exceed MAX_CLAIM_LENGTH on conjunctions / semicolons
    to keep each claim atomic.
    """
    if len(text) <= MAX_CLAIM_LENGTH:
        return [text]
    # Split on "; " or " and " or " but " keeping context
    parts = re.split(r";\s+| and | but | however,? ", text, flags=re.IGNORECASE)
    result = []
    for p in parts:
        p = p.strip()
        if len(p) >= MIN_CLAIM_LENGTH:
            result.append(p)
    return result if result else [text[:MAX_CLAIM_LENGTH]]


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class ClaimExtractor:
    """
    Extract verifiable factual claims from a generated answer.

    Parameters
    ----------
    llm_fn:
        Optional callable ``fn(prompt: str) → str``.  When provided, LLM
        extraction is attempted first.  Pass any chat/completion function —
        OpenAI, Anthropic, local LLaMA, etc.
    spacy_model:
        spaCy model name used as the primary non-LLM strategy.
    split_long_claims:
        If True, claims exceeding MAX_CLAIM_LENGTH are sub-split.
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[str], str]] = None,
        spacy_model: str = "en_core_web_sm",
        split_long_claims: bool = True,
    ) -> None:
        self.llm_fn = llm_fn
        self.spacy_model = spacy_model
        self.split_long_claims = split_long_claims

    # ------------------------------------------------------------------
    def extract(self, answer: str) -> list[Claim]:
        """
        Extract claims from a generated answer string.

        Returns
        -------
        list[Claim]
            Ordered list of claims matching the answer's sentence order.

        Raises
        ------
        ValueError – if answer is empty.
        """
        if not answer or not answer.strip():
            raise ValueError("Answer text must not be empty.")

        raw_texts = self._extract_texts(answer)
        raw_texts = _filter_claims(raw_texts)

        if self.split_long_claims:
            expanded: list[str] = []
            for t in raw_texts:
                expanded.extend(_split_long_claim(t))
            raw_texts = expanded

        claims = _texts_to_claims(answer, raw_texts)
        logger.info(
            "ClaimExtractor: extracted %d claims from answer (%d chars).",
            len(claims), len(answer),
        )
        return claims

    # ------------------------------------------------------------------
    def _extract_texts(self, answer: str) -> list[str]:
        # Strategy 1: LLM
        if self.llm_fn:
            texts = _extract_with_llm(answer, self.llm_fn)
            if texts:
                logger.debug("Claim extraction via LLM: %d claims.", len(texts))
                return texts

        # Strategy 2: spaCy
        if _SPACY_AVAILABLE:
            try:
                texts = _extract_with_spacy(answer, self.spacy_model)
                if texts:
                    logger.debug("Claim extraction via spaCy: %d claims.", len(texts))
                    return texts
            except Exception as exc:
                logger.warning("spaCy claim extraction failed: %s", exc)

        # Strategy 3: NLTK
        if _NLTK_AVAILABLE:
            try:
                texts = _extract_with_nltk(answer)
                if texts:
                    logger.debug("Claim extraction via NLTK: %d claims.", len(texts))
                    return texts
            except Exception as exc:
                logger.warning("NLTK claim extraction failed: %s", exc)

        # Strategy 4: Regex fallback
        texts = _extract_with_regex(answer)
        logger.debug("Claim extraction via regex: %d claims.", len(texts))
        return texts
