"""
Semantic Chunker
================
Splits documents into semantically coherent chunks by detecting topic
boundaries via sentence embeddings + cosine distance.

Algorithm:
  1. Sentence-tokenise the document (spaCy or NLTK fallback).
  2. Embed each sentence with a lightweight local encoder.
  3. Compute cosine distance between consecutive sentence embeddings.
  4. Place a chunk boundary where the distance exceeds the adaptive threshold.
  5. Merge tiny fragments into their neighbour.
  6. Return :class:`~indexing.schemas.chunk.Chunk` objects.

The sentence encoder used here is intentionally lightweight (MiniLM) to
keep chunking fast.  The full embedding (BGE / E5 / OpenAI) is applied
separately in the embeddings layer.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Lazy heavy imports
try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NUMPY_AVAILABLE = False

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TIKTOKEN_AVAILABLE = False

try:
    import spacy
    _SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SPACY_AVAILABLE = False

try:
    import nltk
    _NLTK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NLTK_AVAILABLE = False

from indexing.schemas.chunk import Chunk, ChunkMetadata

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class SemanticChunkerConfig:
    max_tokens: int = 512
    min_tokens: int = 64
    similarity_threshold: float = 0.85     # boundary if cosine sim drops below
    buffer_size: int = 1                   # sentences on each side for context
    breakpoint_percentile: float = 95.0    # adaptive threshold percentile
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    tokeniser: str = "cl100k_base"         # tiktoken encoding
    spacy_model: str = "en_core_web_sm"


# ------------------------------------------------------------------
# Sentence tokenisation
# ------------------------------------------------------------------

def _sentence_split_spacy(text: str, model_name: str) -> list[str]:
    nlp = spacy.load(model_name, disable=["ner", "tagger", "lemmatizer"])
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


def _sentence_split_nltk(text: str) -> list[str]:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    from nltk.tokenize import sent_tokenize
    return [s.strip() for s in sent_tokenize(text) if s.strip()]


def _sentence_split_regex(text: str) -> list[str]:
    """Fallback: split on sentence-ending punctuation followed by whitespace."""
    pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    parts = pattern.split(text)
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(text: str, cfg: SemanticChunkerConfig) -> list[str]:
    if _SPACY_AVAILABLE:
        try:
            return _sentence_split_spacy(text, cfg.spacy_model)
        except Exception as exc:
            logger.warning("spaCy sentence split failed (%s) – trying NLTK.", exc)
    if _NLTK_AVAILABLE:
        try:
            return _sentence_split_nltk(text)
        except Exception as exc:
            logger.warning("NLTK sentence split failed (%s) – using regex.", exc)
    return _sentence_split_regex(text)


# ------------------------------------------------------------------
# Token counting
# ------------------------------------------------------------------

def _count_tokens_tiktoken(text: str, encoding_name: str) -> int:
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def _count_tokens_approx(text: str) -> int:
    return max(1, len(text) // 4)


def _count_tokens(text: str, encoding_name: str) -> int:
    if _TIKTOKEN_AVAILABLE:
        try:
            return _count_tokens_tiktoken(text, encoding_name)
        except Exception:
            pass
    return _count_tokens_approx(text)


# ------------------------------------------------------------------
# Sentence embeddings (lazy load; only used during chunking)
# ------------------------------------------------------------------

_ENCODER_CACHE: dict[str, Any] = {}


def _get_encoder(model_name: str) -> Any:
    if model_name not in _ENCODER_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
            _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
        except ImportError:
            raise RuntimeError(
                "sentence-transformers is required for SemanticChunker. "
                "Install: pip install sentence-transformers"
            )
    return _ENCODER_CACHE[model_name]


def _embed_sentences(sentences: list[str], model_name: str) -> "np.ndarray":
    if not _NUMPY_AVAILABLE:
        raise RuntimeError("numpy is required for SemanticChunker.")
    encoder = _get_encoder(model_name)
    return encoder.encode(sentences, show_progress_bar=False, normalize_embeddings=True)


def _cosine_distances(embeddings: "np.ndarray") -> "np.ndarray":
    """1 − cosine_similarity for consecutive pairs."""
    sims = np.einsum("ij,ij->i", embeddings[:-1], embeddings[1:])
    return 1.0 - sims


# ------------------------------------------------------------------
# Boundary detection
# ------------------------------------------------------------------

def _find_boundaries(
    distances: "np.ndarray",
    threshold: float,
    percentile: float,
) -> list[int]:
    """
    Return sentence indices (0-based) where a new chunk should start.
    Uses a hybrid strategy: adaptive percentile + hard threshold.
    """
    if len(distances) == 0:
        return []

    adaptive_thresh = float(np.percentile(distances, percentile))
    cutoff = max(threshold, adaptive_thresh) if adaptive_thresh < 1.0 else threshold

    boundaries = []
    for i, dist in enumerate(distances):
        if dist > cutoff:
            boundaries.append(i + 1)   # next sentence starts a new chunk
    return boundaries


# ------------------------------------------------------------------
# Chunk assembly
# ------------------------------------------------------------------

def _assemble_chunks(
    sentences: list[str],
    boundaries: list[int],
    cfg: SemanticChunkerConfig,
) -> list[str]:
    """
    Merge sentences into chunks, respecting max/min token constraints.
    """
    boundary_set = set(boundaries)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def _flush() -> None:
        if current:
            chunks.append(" ".join(current).strip())
            current.clear()

    for i, sent in enumerate(sentences):
        sent_tokens = _count_tokens(sent, cfg.tokeniser)

        if i in boundary_set or current_tokens + sent_tokens > cfg.max_tokens:
            if current_tokens >= cfg.min_tokens:
                _flush()
                current_tokens = 0
            # If the accumulated text is too small, don't flush yet (merge forward)

        current.append(sent)
        current_tokens += sent_tokens

    _flush()

    # Post-pass: merge under-sized tail chunks into previous
    if len(chunks) >= 2:
        last_tokens = _count_tokens(chunks[-1], cfg.tokeniser)
        if last_tokens < cfg.min_tokens:
            merged = chunks[-2] + " " + chunks[-1]
            if _count_tokens(merged, cfg.tokeniser) <= cfg.max_tokens:
                chunks = chunks[:-2] + [merged]

    return chunks


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class SemanticChunker:
    """
    Semantically split a document's text into :class:`Chunk` objects.

    Usage
    -----
    ::

        chunker = SemanticChunker(cfg)
        chunks = chunker.chunk(unified_doc)
    """

    def __init__(self, config: Optional[SemanticChunkerConfig] = None) -> None:
        self.cfg = config or SemanticChunkerConfig()

    # ------------------------------------------------------------------
    def chunk(self, doc: Any) -> list[Chunk]:
        """
        Chunk a UnifiedDocument (from ingestion layer).

        Parameters
        ----------
        doc : Any UnifiedDocument with .doc_id/.content/.metadata/.title attributes.
        """
        text: str = getattr(doc, "content", "") or ""
        if not text.strip():
            logger.warning("Empty content for doc %s – skipping.", getattr(doc, "source_path", "?"))
            return []

        doc_id: str = self._get_doc_id(doc)
        parent_doc: str = getattr(getattr(doc, "metadata", {}), "get", lambda k, d="": d)("file_name") \
                          or getattr(doc, "source_path", "")
        raw_meta: dict = getattr(doc, "metadata", {}) or {}
        chunk_meta = ChunkMetadata.from_document_metadata(raw_meta)

        return self._chunk_text(
            text=text,
            doc_id=doc_id,
            parent_doc=parent_doc,
            metadata=chunk_meta,
            section="",
        )

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        parent_doc: str = "",
        section: str = "",
        metadata: Optional[ChunkMetadata] = None,
    ) -> list[Chunk]:
        """Chunk a raw string directly (useful for testing / pipelines)."""
        return self._chunk_text(
            text=text,
            doc_id=doc_id,
            parent_doc=parent_doc,
            section=section,
            metadata=metadata or ChunkMetadata(),
        )

    # ------------------------------------------------------------------
    def _chunk_text(
        self,
        text: str,
        doc_id: str,
        parent_doc: str,
        metadata: ChunkMetadata,
        section: str,
    ) -> list[Chunk]:
        sentences = _split_sentences(text, self.cfg)
        if not sentences:
            return []

        # For very short docs, return a single chunk
        total_tokens = _count_tokens(text, self.cfg.tokeniser)
        if total_tokens <= self.cfg.max_tokens or len(sentences) < 3:
            return [self._make_chunk(text, doc_id, 0, parent_doc, section, metadata, 0, len(text))]

        # Embed sentences and find semantic boundaries
        try:
            embeddings = _embed_sentences(sentences, self.cfg.embedding_model)
            distances = _cosine_distances(embeddings)
            boundaries = _find_boundaries(
                distances, 1.0 - self.cfg.similarity_threshold, self.cfg.breakpoint_percentile
            )
        except Exception as exc:
            logger.warning("Semantic boundary detection failed (%s) – falling back to fixed splits.", exc)
            boundaries = list(range(self.cfg.max_tokens, len(sentences), self.cfg.max_tokens // 10))

        raw_chunks = _assemble_chunks(sentences, boundaries, self.cfg)

        # Build Chunk objects with character offsets
        chunks: list[Chunk] = []
        cursor = 0
        for idx, chunk_text in enumerate(raw_chunks):
            start = text.find(chunk_text[:40], cursor)
            if start == -1:
                start = cursor
            end = start + len(chunk_text)
            chunks.append(
                self._make_chunk(chunk_text, doc_id, idx, parent_doc, section, metadata, start, end)
            )
            cursor = end

        logger.info(
            "SemanticChunker produced %d chunks for doc '%s'.",
            len(chunks), doc_id,
        )
        return chunks

    def _make_chunk(
        self,
        text: str,
        doc_id: str,
        index: int,
        parent_doc: str,
        section: str,
        metadata: ChunkMetadata,
        start: int,
        end: int,
    ) -> Chunk:
        return Chunk(
            doc_id=doc_id,
            chunk_index=index,
            chunk_text=text,
            token_count=_count_tokens(text, self.cfg.tokeniser),
            parent_doc=parent_doc,
            section=section,
            metadata=metadata,
            start_char=start,
            end_char=end,
            chunk_type="semantic",
        )

    @staticmethod
    def _get_doc_id(doc: Any) -> str:
        for attr in ("doc_id", "content_hash", "source_path"):
            v = getattr(doc, attr, None)
            if v:
                return str(v)
        return "unknown"
