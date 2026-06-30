"""
BGE Embeddings
==============
Provider for BAAI/bge-large-en-v1.5 (and all other BGE variants).

BGE requires a task-specific instruction prefix for queries at retrieval
time, but NOT for passage encoding.  This implementation handles that
automatically based on the ``encode_type`` parameter.

Ref: https://huggingface.co/BAAI/bge-large-en-v1.5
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

# BGE query instruction prefix (used at retrieval, not ingestion)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_DEFAULT_BATCH_SIZE = 64
_DEFAULT_MAX_LENGTH = 512


class BGEEmbeddings:
    """
    Embed :class:`Chunk` objects using a BGE sentence-transformer model.

    Parameters
    ----------
    model_name:     HuggingFace model identifier.
    dimension:      Expected embedding dimension (validated at runtime).
    device:         ``"cuda"``, ``"cpu"``, or ``None`` (auto-detect).
    batch_size:     Number of texts per forward pass.
    max_length:     Token truncation length for the tokeniser.
    normalize:      Whether to L2-normalise output vectors.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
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
        self._model: Optional[SentenceTransformer] = None

    # ------------------------------------------------------------------
    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading BGE model '%s' on device '%s'.", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = self.max_length
        return self._model

    # ------------------------------------------------------------------
    def embed_chunks(self, chunks: list[Chunk]) -> EmbeddingBatch:
        """
        Embed a list of :class:`Chunk` objects (passage encoding, no prefix).
        Returns an :class:`EmbeddingBatch`.
        """
        if not chunks:
            return EmbeddingBatch(model=self.model_name, model_version="", dimension=self.dimension)

        texts = [c.chunk_text for c in chunks]
        vectors = self._encode(texts, add_query_prefix=False)
        self._validate_dimension(vectors[0])

        embeddings = [
            Embedding(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                embedding_model=self.model_name,
                model_version=self._model_version(),
                embedding_dimension=len(vec),
                vector=vec,
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        return EmbeddingBatch(
            model=self.model_name,
            model_version=self._model_version(),
            dimension=self.dimension,
            embeddings=embeddings,
        )

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a retrieval query (adds BGE instruction prefix).
        Returns a flat list of floats.
        """
        vectors = self._encode([query], add_query_prefix=True)
        return vectors[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed raw strings (passage mode)."""
        return self._encode(texts, add_query_prefix=False)

    # ------------------------------------------------------------------
    def _encode(self, texts: list[str], add_query_prefix: bool) -> list[list[float]]:
        if add_query_prefix:
            texts = [_BGE_QUERY_PREFIX + t for t in texts]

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
            "BGE encoded %d texts in %.2fs (%.1f texts/s).",
            len(texts), elapsed, len(texts) / max(elapsed, 1e-6),
        )
        return [row.tolist() for row in raw]

    def _validate_dimension(self, vec: list[float]) -> None:
        if len(vec) != self.dimension:
            logger.warning(
                "BGE dimension mismatch: expected %d, got %d. "
                "Update `dimension` in provider config.",
                self.dimension, len(vec),
            )
            self.dimension = len(vec)

    def _model_version(self) -> str:
        """Return a best-effort version string from the loaded model."""
        try:
            return self.model[0].auto_model.config._name_or_path
        except Exception:
            return self.model_name

    @staticmethod
    def _auto_device() -> str:
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            return "cuda"
        return "cpu"
