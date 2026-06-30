"""
Custom exception hierarchy for ORION RAG Studio.
All application exceptions derive from RAGBaseError.
"""
from __future__ import annotations


class RAGBaseError(Exception):
    """Base class for all ORION RAG exceptions."""

    def __init__(self, message: str, code: str = "RAG_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.code = code

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(code={self.code!r}, message={self.message!r})"


# ─── Ingestion Errors ──────────────────────────────────────────────────────────

class DocumentLoadError(RAGBaseError):
    """Raised when a document cannot be loaded or parsed."""
    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"Failed to load document '{path}': {reason}", "LOAD_ERROR")


class UnsupportedDocumentTypeError(RAGBaseError):
    """Raised when the document type is not supported."""
    def __init__(self, doc_type: str) -> None:
        super().__init__(f"Unsupported document type: '{doc_type}'", "UNSUPPORTED_TYPE")


# ─── Indexing Errors ──────────────────────────────────────────────────────────

class ChunkingError(RAGBaseError):
    """Raised when document chunking fails."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Chunking failed: {reason}", "CHUNK_ERROR")


class EmbeddingError(RAGBaseError):
    """Raised when embedding generation fails."""
    def __init__(self, model: str, reason: str) -> None:
        super().__init__(f"Embedding error for model '{model}': {reason}", "EMBED_ERROR")


class VectorStoreError(RAGBaseError):
    """Raised when a vector store operation fails."""
    def __init__(self, store: str, reason: str) -> None:
        super().__init__(f"Vector store '{store}' error: {reason}", "VECTOR_STORE_ERROR")


# ─── Retrieval Errors ─────────────────────────────────────────────────────────

class RetrievalError(RAGBaseError):
    """Raised when retrieval fails."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Retrieval failed: {reason}", "RETRIEVAL_ERROR")


class QueryTooLongError(RAGBaseError):
    """Raised when the user query exceeds the maximum length."""
    def __init__(self, length: int, max_length: int) -> None:
        super().__init__(
            f"Query length {length} exceeds maximum {max_length}",
            "QUERY_TOO_LONG",
        )


# ─── Generation Errors ────────────────────────────────────────────────────────

class GenerationError(RAGBaseError):
    """Raised when LLM generation fails."""
    def __init__(self, model: str, reason: str) -> None:
        super().__init__(f"Generation failed for model '{model}': {reason}", "GEN_ERROR")


class LowConfidenceError(RAGBaseError):
    """Raised when confidence score is below the configured threshold."""
    def __init__(self, score: float, threshold: float) -> None:
        super().__init__(
            f"Confidence {score:.2f} below threshold {threshold:.2f}",
            "LOW_CONFIDENCE",
        )
        self.score = score
        self.threshold = threshold


# ─── Auth Errors ──────────────────────────────────────────────────────────────

class AuthenticationError(RAGBaseError):
    """Raised when API key validation fails."""
    def __init__(self) -> None:
        super().__init__("Invalid or missing API key", "AUTH_ERROR")


class AuthorizationError(RAGBaseError):
    """Raised when the caller lacks permission for the requested resource."""
    def __init__(self, resource: str) -> None:
        super().__init__(f"Access denied to resource: {resource}", "AUTHZ_ERROR")


# ─── Infrastructure Errors ────────────────────────────────────────────────────

class CacheError(RAGBaseError):
    """Raised on Redis cache failures."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Cache error: {reason}", "CACHE_ERROR")


class DatabaseError(RAGBaseError):
    """Raised on database connection or query failures."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Database error: {reason}", "DB_ERROR")
