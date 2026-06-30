"""
Application-wide constants — values that are fixed and not user-configurable.
"""
from __future__ import annotations

# ─── Supported Document Types ──────────────────────────────────────────────────
SUPPORTED_FILE_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".html", ".htm",
    ".md", ".mdx", ".txt", ".eml", ".msg",
}

# ─── Embedding Models ───────────────────────────────────────────────────────────
EMBEDDING_MODELS = {
    "bge-large": "BAAI/bge-large-en-v1.5",
    "e5-large": "intfloat/e5-large-v2",
    "gte-large": "Alibaba-NLP/gte-large",
    "openai-3-large": "text-embedding-3-large",
    "openai-3-small": "text-embedding-3-small",
    "voyage-large": "voyage-large-2",
}

EMBEDDING_DIMENSIONS = {
    "BAAI/bge-large-en-v1.5": 1024,
    "intfloat/e5-large-v2": 1024,
    "Alibaba-NLP/gte-large": 1024,
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "voyage-large-2": 1536,
}

# ─── Reranker Models ────────────────────────────────────────────────────────────
RERANKER_MODELS = {
    "bge-reranker-large": "BAAI/bge-reranker-large",
    "bge-reranker-v2": "BAAI/bge-reranker-v2-m3",
    "ms-marco": "cross-encoder/ms-marco-MiniLM-L-12-v2",
}

# ─── LLM Models ─────────────────────────────────────────────────────────────────
LLM_MODELS = {
    "gpt-4o": {"provider": "openai", "context_window": 128_000},
    "gpt-4.1": {"provider": "openai", "context_window": 1_000_000},
    "claude-sonnet": {"provider": "anthropic", "context_window": 200_000},
    "gemini-2.5": {"provider": "google", "context_window": 1_000_000},
}

# ─── Qdrant ─────────────────────────────────────────────────────────────────────
QDRANT_DEFAULT_COLLECTION = "orion_rag"
QDRANT_VECTOR_FIELD = "embedding"
QDRANT_PAYLOAD_FIELDS = ["chunk_id", "doc_id", "section", "chunk_text", "source", "page"]

# ─── BM25 ───────────────────────────────────────────────────────────────────────
BM25_K1 = 1.5
BM25_B = 0.75

# ─── Confidence Scoring Weights ─────────────────────────────────────────────────
CONFIDENCE_WEIGHTS = {
    "retrieval_score": 0.40,
    "rerank_score": 0.30,
    "source_quality": 0.20,
    "freshness": 0.10,
}

# ─── Cache Key Prefixes ─────────────────────────────────────────────────────────
CACHE_PREFIX_EMBEDDING = "embedding:"
CACHE_PREFIX_RETRIEVAL = "retrieval:"
CACHE_PREFIX_RESPONSE = "response:"
CACHE_PREFIX_CITATION = "citation:"

# ─── API ────────────────────────────────────────────────────────────────────────
API_V1_PREFIX = "/api/v1"
MAX_QUERY_LENGTH = 2000
MAX_DOCUMENTS_PER_REQUEST = 100
