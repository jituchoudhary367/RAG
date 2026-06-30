"""
E5 / GTE Embeddings
====================
Provider for intfloat/e5-large-v2, intfloat/e5-mistral-7b-instruct,
and Alibaba-NLP/gte-large (same SentenceTransformer interface).

E5 requires prepending "query: " or "passage: " to every input.
GTE models do NOT require prefixes.

Ref:
  https://huggingface.co/intfloat/e5-large-v2
  https://huggingface.co/Alibaba-NLP/gte-large
"""

from __future__ import annotations

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ST_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding, EmbeddingBatch

# Models that need E5-style prefixes
_E5_MODELS = {"e5", "intfloat"}

_DEFAULT_BATCH_SIZE = 64
_DEFAULT_MAX_LENGTH = 512


def _needs_prefix(model_name: str) -> bool:
    lower = model_name.lower()
    return any(k in lower for k in _E5_MODELS)


class E5Embeddings:
    """
    Embed :class:`Chunk` objects using E5 or GTE sentence-transformer models.

    Automatically handles the ``passage: `` / ``query: `` prefix requirement
    for E5 models, and skips them for GTE.

    Parameters
    ----------
    model_name:  HuggingFace model identifier.
    dimension:   Expected embedding dimension (validated at runtime).
    device:      ``"cuda"``, ``"cpu"``, or ``None`` (auto-detect).
    batch_size:  Texts per forward pass.
    max_length:  Tokeniser truncation length.
    normalize:   Whether to L2-normalise vectors.
    """

    def __init__(
        self,
        model_name: str = "intfloat/e5-large-v2",
        dimension: int = 1024,
        device: Optional[str] = None,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        max_length: int = _DEFAULT_MAX_LENGTH,
        normalize: bool = True,
        **_kwargs,
    ) -> None:
        if not _ST_AVAILABLE:
            raise RuntimeError(
                "sentence-transformers is required. "
                "Install: pip install sentence-transformers"
            )
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_length = max_length
        self.normalize = normalize
        self.device = device or self._auto_device()
        self._use_prefix = _needs_prefix(model_name)
        self._model: Optional[SentenceTransformer] = None

        logger.debug(
            "E5Embeddings model='%s' use_prefix=%s device='%s'.",
            model_name, self._use_prefix, self.device,
        )

    # ------------------------------------------------------------------
    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading model '%s' on device '%s'.", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = self.max_length
        return self._model

    # ------------------------------------------------------------------
    def embed_chunks(self, chunks: list[Chunk]) -> EmbeddingBatch:
        """Encode a list of Chunks in passage mode."""
        if not chunks:
            return EmbeddingBatch(model=self.model_name, model_version="", dimension=self.dimension)

        texts = [c.chunk_text for c in chunks]
        vectors = self._encode(texts, passage=True)
        self._validate_dimension(vectors[0])

        embeddings = [
            Embedding(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                embedding_model=self.model_name,
                model_version=self.model_name,
                embedding_dimension=len(vec),
                vector=vec,
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        return EmbeddingBatch(
            model=self.model_name,
            model_version=self.model_name,
            dimension=self.dimension,
            embeddings=embeddings,
        )

    def embed_query(self, query: str) -> list[float]:
        """Encode a retrieval query."""
        return self._encode([query], passage=False)[0]

    def embed_texts(self, texts: list[str], passage: bool = True) -> list[list[float]]:
        return self._encode(texts, passage=passage)

    # ------------------------------------------------------------------
    def _encode(self, texts: list[str], passage: bool) -> list[list[float]]:
        if self._use_prefix:
            prefix = "passage: " if passage else "query: "
            texts = [prefix + t for t in texts]

        t0 = time.perf_counter()
        raw = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        elapsed = time.perf_counter() - t0
        logger.debug(
            "E5/GTE encoded %d texts in %.2fs.", len(texts), elapsed
        )
        return [row.tolist() for row in raw]

    def _validate_dimension(self, vec: list[float]) -> None:
        if len(vec) != self.dimension:
            logger.warning(
                "Dimension mismatch: expected %d, got %d.",
                self.dimension, len(vec),
            )
            self.dimension = len(vec)

    @staticmethod
    def _auto_device() -> str:
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            return "cuda"
        return "cpu"
