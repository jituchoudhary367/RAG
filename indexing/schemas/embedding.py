"""
Embedding Schema
================
Canonical representation of a vector embedding produced by any embedding model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Embedding:
    """
    A dense vector embedding for a single chunk.

    Parameters
    ----------
    chunk_id:           Matches :attr:`Chunk.chunk_id`.
    embedding_model:    Model identifier string (e.g. "bge-large-en-v1.5").
    embedding_dimension: Length of the vector (validated against len(vector)).
    vector:             The actual float embedding.
    doc_id:             Propagated for join efficiency in vector stores.
    model_version:      Optional semantic version / commit SHA of the model.
    created_at:         Unix timestamp of embedding creation.
    """
    chunk_id: str
    embedding_model: str
    embedding_dimension: int
    vector: list[float]
    doc_id: str = ""
    model_version: str = ""
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.vector:
            raise ValueError("vector must not be empty.")
        if len(self.vector) != self.embedding_dimension:
            raise ValueError(
                f"embedding_dimension={self.embedding_dimension} does not match "
                f"len(vector)={len(self.vector)}."
            )

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "embedding_model": self.embedding_model,
            "model_version": self.model_version,
            "embedding_dimension": self.embedding_dimension,
            "vector": self.vector,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Embedding":
        return cls(**data)

    # ------------------------------------------------------------------
    def cosine_similarity(self, other: "Embedding") -> float:
        """Compute cosine similarity between two embeddings in pure Python."""
        if self.embedding_dimension != other.embedding_dimension:
            raise ValueError("Embedding dimensions do not match.")
        dot = sum(a * b for a, b in zip(self.vector, other.vector))
        mag_a = sum(x * x for x in self.vector) ** 0.5
        mag_b = sum(x * x for x in other.vector) ** 0.5
        if mag_a == 0.0 or mag_b == 0.0:
            return 0.0
        return dot / (mag_a * mag_b)


@dataclass
class EmbeddingBatch:
    """Container for a batch of embeddings from a single model run."""
    model: str
    model_version: str
    dimension: int
    embeddings: list[Embedding] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def __len__(self) -> int:
        return len(self.embeddings)

    def by_chunk_id(self, chunk_id: str) -> Optional[Embedding]:
        for emb in self.embeddings:
            if emb.chunk_id == chunk_id:
                return emb
        return None
