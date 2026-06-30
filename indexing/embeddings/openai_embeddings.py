"""
OpenAI / Voyage Embeddings
===========================
Provider for:
  • OpenAI   text-embedding-3-large / text-embedding-3-small / text-embedding-ada-002
  • Voyage AI voyage-large-2 / voyage-2  (OpenAI-compatible REST interface)

Features
--------
  • Automatic batching with configurable batch size
  • Exponential back-off on rate-limit (429) and transient (5xx) errors
  • Token budget enforcement before sending (avoids wasteful API calls)
  • Dimension reduction support (text-embedding-3-* only)
  • Thread-safe client construction
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI, APIStatusError, APIConnectionError, RateLimitError
    _OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OPENAI_AVAILABLE = False

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TIKTOKEN_AVAILABLE = False

from indexing.schemas.chunk import Chunk
from indexing.schemas.embedding import Embedding, EmbeddingBatch

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
_DEFAULT_BATCH_SIZE = 512          # OpenAI allows up to 2048 inputs/request
_MAX_RETRIES = 5
_BACKOFF_BASE = 1.5                # seconds
_OPENAI_TOKEN_LIMIT = 8191         # hard limit per text for ada-002 / 3-*
_MODEL_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
    "voyage-large-2": 1536,
    "voyage-2": 1024,
}


def _truncate_to_token_limit(text: str, limit: int, encoding: str = "cl100k_base") -> str:
    if not _TIKTOKEN_AVAILABLE:
        # Approximate: 4 chars/token
        return text[:limit * 4]
    enc = tiktoken.get_encoding(encoding)
    tokens = enc.encode(text)
    if len(tokens) <= limit:
        return text
    return enc.decode(tokens[:limit])


class OpenAIEmbeddings:
    """
    Embed :class:`Chunk` objects via the OpenAI embeddings API.

    Also supports Voyage AI by overriding ``base_url`` and ``api_key_env``.

    Parameters
    ----------
    model_name:     OpenAI model string.
    dimension:      Override embedding dimension (text-embedding-3-* only).
    api_key_env:    Name of the environment variable holding the API key.
    base_url:       Override API base URL (for Voyage or self-hosted proxies).
    batch_size:     Texts per API request.
    max_retries:    Retry attempts on transient errors.
    timeout:        HTTP timeout in seconds.
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        dimension: int = 3072,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: Optional[str] = None,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        max_retries: int = _MAX_RETRIES,
        timeout: float = 60.0,
        **_kwargs,
    ) -> None:
        if not _OPENAI_AVAILABLE:
            raise RuntimeError(
                "openai package is required. Install: pip install openai"
            )
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = timeout
        self.base_url = base_url

        # Resolve dimension: explicit arg overrides registry default
        self.dimension = dimension or _MODEL_DIMENSIONS.get(model_name, dimension)

        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"API key not found. Set the '{api_key_env}' environment variable."
            )

        client_kwargs: dict = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": 0,   # We handle retries ourselves for finer control
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = OpenAI(**client_kwargs)
        logger.info(
            "OpenAIEmbeddings model='%s' dim=%d base_url=%s",
            model_name, self.dimension, base_url or "default",
        )

    # ------------------------------------------------------------------
    def embed_chunks(self, chunks: list[Chunk]) -> EmbeddingBatch:
        """Embed a list of Chunks. Returns EmbeddingBatch."""
        if not chunks:
            return EmbeddingBatch(
                model=self.model_name, model_version="", dimension=self.dimension
            )

        texts = [
            _truncate_to_token_limit(c.chunk_text, _OPENAI_TOKEN_LIMIT)
            for c in chunks
        ]
        vectors = self._encode_batch(texts)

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
        """Embed a single query string. Returns float list."""
        query = _truncate_to_token_limit(query, _OPENAI_TOKEN_LIMIT)
        return self._encode_batch([query])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed arbitrary strings (no Chunk objects needed)."""
        texts = [_truncate_to_token_limit(t, _OPENAI_TOKEN_LIMIT) for t in texts]
        return self._encode_batch(texts)

    # ------------------------------------------------------------------
    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Split texts into batches, call the API with retries, return vectors
        in the same order as the input.
        """
        all_vectors: list[list[float]] = []
        total = len(texts)

        for batch_start in range(0, total, self.batch_size):
            batch = texts[batch_start: batch_start + self.batch_size]
            vectors = self._call_with_retry(batch)
            all_vectors.extend(vectors)
            logger.debug(
                "Embedded batch %d–%d / %d.",
                batch_start, batch_start + len(batch), total,
            )

        return all_vectors

    def _call_with_retry(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict = {"model": self.model_name, "input": texts}

        # Dimension reduction only works with text-embedding-3-*
        if "3-" in self.model_name and self.dimension != _MODEL_DIMENSIONS.get(self.model_name):
            kwargs["dimensions"] = self.dimension

        last_exc: Exception = RuntimeError("Unknown error")
        for attempt in range(self.max_retries):
            try:
                response = self._client.embeddings.create(**kwargs)
                # API returns data sorted by index — sort defensively
                sorted_data = sorted(response.data, key=lambda d: d.index)
                return [item.embedding for item in sorted_data]

            except RateLimitError as exc:
                wait = _BACKOFF_BASE ** (attempt + 1)
                logger.warning(
                    "Rate limit hit (attempt %d/%d). Waiting %.1fs.",
                    attempt + 1, self.max_retries, wait,
                )
                time.sleep(wait)
                last_exc = exc

            except APIConnectionError as exc:
                wait = _BACKOFF_BASE ** attempt
                logger.warning(
                    "Connection error (attempt %d/%d): %s. Waiting %.1fs.",
                    attempt + 1, self.max_retries, exc, wait,
                )
                time.sleep(wait)
                last_exc = exc

            except APIStatusError as exc:
                if exc.status_code >= 500:
                    wait = _BACKOFF_BASE ** attempt
                    logger.warning(
                        "Server error %d (attempt %d/%d). Waiting %.1fs.",
                        exc.status_code, attempt + 1, self.max_retries, wait,
                    )
                    time.sleep(wait)
                    last_exc = exc
                else:
                    # 4xx (except 429 handled above) – don't retry
                    raise

        raise RuntimeError(
            f"Embedding API call failed after {self.max_retries} retries."
        ) from last_exc
