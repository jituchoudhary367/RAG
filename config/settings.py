"""
Centralized application settings using Pydantic BaseSettings.
All values are loaded from environment variables / .env file.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── App ───────────────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    app_name: str = "ORION RAG Studio"
    app_version: str = "1.0.0"
    app_secret_key: str = "change-me-in-production-32-chars!!"
    api_key_header: str = "X-API-Key"
    log_level: str = "INFO"
    debug: bool = False

    # ─── LLM Providers ─────────────────────────────────────────────────────────
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    default_llm_model: str = "gpt-4o"
    default_embedding_model: str = "BAAI/bge-large-en-v1.5"

    # ─── Specialized APIs ───────────────────────────────────────────────────────
    cohere_api_key: str = ""
    voyage_api_key: str = ""
    unstructured_api_key: str = ""

    # ─── Vector Stores ──────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "orion_rag"
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_environment: str = "gcp-starter"
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""

    # ─── Search Engines ─────────────────────────────────────────────────────────
    elasticsearch_url: str = "http://localhost:9200"
    opensearch_url: str = "http://localhost:9200"

    # ─── Databases ──────────────────────────────────────────────────────────────
    database_url: str = "postgresql://postgres:password@localhost:5432/rag_memory"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # ─── Kafka ──────────────────────────────────────────────────────────────────
    kafka_broker_url: str = "localhost:9092"

    # ─── Observability ──────────────────────────────────────────────────────────
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langchain_api_key: str = ""
    langchain_project: str = "orion_rag"
    langchain_tracing_v2: bool = True
    phoenix_port: int = 6006

    # ─── Pipeline Settings ──────────────────────────────────────────────────────
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    default_top_k: int = Field(default=10, ge=1, le=100)
    reranker_top_n: int = Field(default=100, ge=1)
    embedding_dimension: int = 1024
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ─── Cache TTLs (seconds) ───────────────────────────────────────────────────
    embedding_cache_ttl: int = 60 * 60 * 24 * 30   # 30 days
    retrieval_cache_ttl: int = 60 * 60 * 24         # 24 hours
    response_cache_ttl: int = 60 * 60 * 6           # 6 hours

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return v.upper()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
