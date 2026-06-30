"""
schemas/cluster_config.py

Pydantic schemas for all scalability layer configuration and status objects.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ClusterStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    INITIALISING = "initialising"
    UNKNOWN = "unknown"


class ReplicationPolicy(str, Enum):
    ASYNC = "async"
    SYNC = "sync"
    QUORUM = "quorum"


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------

class QdrantNodeConfig(BaseModel):
    host: str
    port: int = Field(6333, ge=1, le=65535)
    grpc_port: int = Field(6334, ge=1, le=65535)
    tls: bool = False
    api_key: Optional[str] = None

    model_config = {"frozen": True}


class QdrantClusterConfig(BaseModel):
    cluster_id: str
    nodes: list[QdrantNodeConfig] = Field(..., min_length=1)
    replication_factor: int = Field(3, ge=1)
    shard_count: int = Field(6, ge=1)
    write_consistency: ReplicationPolicy = ReplicationPolicy.QUORUM
    connection_timeout_s: float = Field(5.0, gt=0)
    max_retries: int = Field(3, ge=0)

    @field_validator("cluster_id")
    @classmethod
    def id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("cluster_id must not be blank")
        return v

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# OpenSearch
# ---------------------------------------------------------------------------

class OpenSearchNodeConfig(BaseModel):
    host: str
    port: int = Field(9200, ge=1, le=65535)
    scheme: str = Field("https", pattern=r"^https?$")
    username: Optional[str] = None
    password: Optional[str] = None
    verify_certs: bool = True

    model_config = {"frozen": True}


class OpenSearchClusterConfig(BaseModel):
    cluster_id: str
    nodes: list[OpenSearchNodeConfig] = Field(..., min_length=1)
    index_replicas: int = Field(2, ge=0)
    index_shards: int = Field(5, ge=1)
    request_timeout_s: float = Field(30.0, gt=0)
    max_retries: int = Field(3, ge=0)
    sniff_on_start: bool = True
    sniff_on_failure: bool = True

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Kafka
# ---------------------------------------------------------------------------

class KafkaConfig(BaseModel):
    bootstrap_servers: list[str] = Field(..., min_length=1)
    topic: str
    group_id: Optional[str] = None
    max_retries: int = Field(5, ge=0)
    retry_backoff_ms: int = Field(500, ge=0)
    request_timeout_ms: int = Field(30_000, gt=0)
    security_protocol: str = Field("SASL_SSL", pattern=r"^(PLAINTEXT|SSL|SASL_PLAINTEXT|SASL_SSL)$")
    sasl_mechanism: Optional[str] = None
    sasl_username: Optional[str] = None
    sasl_password: Optional[str] = None
    enable_idempotence: bool = True         # producer-only
    acks: str = Field("all", pattern=r"^(0|1|all)$")  # producer-only
    auto_offset_reset: str = Field("earliest", pattern=r"^(earliest|latest|none)$")  # consumer-only
    max_poll_records: int = Field(500, ge=1)  # consumer-only

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

class CeleryConfig(BaseModel):
    broker_url: str
    result_backend: str
    task_serializer: str = "json"
    result_serializer: str = "json"
    accept_content: list[str] = Field(default_factory=lambda: ["json"])
    task_acks_late: bool = True
    worker_prefetch_multiplier: int = Field(1, ge=1)
    task_max_retries: int = Field(3, ge=0)
    task_default_retry_delay_s: int = Field(60, ge=1)
    worker_concurrency: int = Field(4, ge=1)

    model_config = {"frozen": True}


class RayConfig(BaseModel):
    address: str = "auto"
    num_cpus: Optional[int] = Field(None, ge=1)
    num_gpus: Optional[int] = Field(None, ge=0)
    object_store_memory_bytes: Optional[int] = None
    dashboard_host: str = "0.0.0.0"
    dashboard_port: int = Field(8265, ge=1, le=65535)
    runtime_env: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

class RateLimiterConfig(BaseModel):
    requests_per_minute: int = Field(60, ge=1)
    burst_size: int = Field(10, ge=1)
    per_ip: bool = True
    per_api_key: bool = True

    model_config = {"frozen": True}


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(8000, ge=1, le=65535)
    workers: int = Field(4, ge=1)
    reload: bool = False
    log_level: str = Field("info", pattern=r"^(critical|error|warning|info|debug|trace)$")
    cors_origins: list[str] = Field(default_factory=list)
    rate_limiter: RateLimiterConfig = Field(default_factory=RateLimiterConfig)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Full cluster status
# ---------------------------------------------------------------------------

class NodeHealth(BaseModel):
    node_id: str
    host: str
    status: ClusterStatus
    latency_ms: Optional[float] = None
    error: Optional[str] = None

    model_config = {"frozen": True}


class ClusterHealth(BaseModel):
    cluster_id: str
    qdrant_nodes: int
    opensearch_nodes: int
    worker_count: int
    replicas: int
    status: ClusterStatus
    node_health: list[NodeHealth] = Field(default_factory=list)
    checked_at: Optional[str] = None     # ISO-8601

    model_config = {"frozen": True}
