"""
retrieval/qdrant_cluster.py

Production Qdrant cluster client with connection pooling, automatic
failover, health-checking, and retry logic.
"""

from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager
from typing import Any, Generator, Optional

from scalability.schemas.cluster_config import (
    ClusterStatus,
    NodeHealth,
    QdrantClusterConfig,
    QdrantNodeConfig,
)

logger = logging.getLogger(__name__)

_HEALTH_CHECK_INTERVAL_S = 30.0


class QdrantNodeClient:
    """Wraps a single Qdrant node connection."""

    def __init__(self, node: QdrantNodeConfig) -> None:
        self.node = node
        self._client: Any = None
        self._healthy = True
        self._last_check: float = 0.0

    @property
    def healthy(self) -> bool:
        return self._healthy

    def client(self) -> Any:
        if self._client is None:
            self._client = self._connect()
        return self._client

    def _connect(self) -> Any:
        try:
            from qdrant_client import QdrantClient  # type: ignore[import]
            from qdrant_client.http import models as qmodels  # noqa: F401

            kwargs: dict[str, Any] = {
                "host": self.node.host,
                "port": self.node.port,
                "grpc_port": self.node.grpc_port,
                "prefer_grpc": True,
                "timeout": 10,
            }
            if self.node.api_key:
                kwargs["api_key"] = self.node.api_key
            if self.node.tls:
                kwargs["https"] = True

            client = QdrantClient(**kwargs)
            logger.info("Connected to Qdrant node %s:%d", self.node.host, self.node.port)
            return client
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is not installed. pip install qdrant-client"
            ) from exc

    def ping(self) -> bool:
        try:
            self.client().get_collections()
            self._healthy = True
        except Exception as exc:
            logger.warning(
                "Qdrant node %s:%d ping failed: %s",
                self.node.host, self.node.port, exc
            )
            self._healthy = False
        self._last_check = time.monotonic()
        return self._healthy

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


class QdrantClusterClient:
    """
    Multi-node Qdrant cluster client with automatic failover.

    Reads are load-balanced across healthy nodes using random selection.
    Writes are broadcast to all nodes to maintain consistency, unless
    the native Qdrant cluster replication is handling distribution
    (in which case a single write to any node suffices — set
    ``broadcast_writes=False``).

    Args:
        config:           Cluster configuration.
        broadcast_writes: Write to all nodes (True) or rely on Qdrant's
                          built-in replication (False).
    """

    def __init__(
        self,
        config: QdrantClusterConfig,
        broadcast_writes: bool = False,
    ) -> None:
        self.config = config
        self.broadcast_writes = broadcast_writes
        self._nodes: list[QdrantNodeClient] = [
            QdrantNodeClient(n) for n in config.nodes
        ]
        self._last_health_sweep: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        query_filter: Optional[Any] = None,
        with_payload: bool = True,
    ) -> list[Any]:
        """
        Vector similarity search with automatic retry on node failure.

        Args:
            collection_name: Target Qdrant collection.
            query_vector:    Query embedding.
            limit:           Number of results.
            query_filter:    Optional Qdrant filter object.
            with_payload:    Include payload in results.

        Returns:
            List of ScoredPoint results.
        """
        return self._with_retry(
            self._do_search,
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=with_payload,
        )

    def upsert(self, collection_name: str, points: list[Any]) -> None:
        """
        Upsert points into the collection.

        When ``broadcast_writes=True`` every healthy node receives the write
        independently (useful when Qdrant cluster replication is disabled).
        """
        if self.broadcast_writes:
            nodes = self._healthy_nodes()
            if not nodes:
                raise RuntimeError("No healthy Qdrant nodes available for write")
            errors: list[str] = []
            for node in nodes:
                try:
                    node.client().upsert(
                        collection_name=collection_name,
                        points=points,
                        wait=True,
                    )
                except Exception as exc:
                    errors.append(f"{node.node.host}: {exc}")
            if len(errors) == len(nodes):
                raise RuntimeError(
                    f"All Qdrant writes failed: {'; '.join(errors)}"
                )
            if errors:
                logger.warning(
                    "Qdrant partial write failure on %d/%d nodes: %s",
                    len(errors), len(nodes), errors,
                )
        else:
            self._with_retry(
                lambda node: node.client().upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=True,
                )
            )

    def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        distance: str = "Cosine",
    ) -> None:
        """Create collection on the primary node (Qdrant replicates internally)."""
        from qdrant_client.http import models as qmodels  # type: ignore[import]

        node = self._primary_node()
        node.client().recreate_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance[distance.upper()],
            ),
            replication_factor=self.config.replication_factor,
            shard_number=self.config.shard_count,
        )
        logger.info(
            "Collection '%s' created on cluster %s "
            "(shards=%d replication=%d)",
            collection_name,
            self.config.cluster_id,
            self.config.shard_count,
            self.config.replication_factor,
        )

    def health_check(self) -> list[NodeHealth]:
        """Ping all nodes and return their health status."""
        results: list[NodeHealth] = []
        for node_client in self._nodes:
            ok = node_client.ping()
            results.append(
                NodeHealth(
                    node_id=f"{node_client.node.host}:{node_client.node.port}",
                    host=node_client.node.host,
                    status=ClusterStatus.HEALTHY if ok else ClusterStatus.UNHEALTHY,
                )
            )
        self._last_health_sweep = time.monotonic()
        return results

    def close(self) -> None:
        for n in self._nodes:
            n.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _healthy_nodes(self) -> list[QdrantNodeClient]:
        self._maybe_refresh_health()
        return [n for n in self._nodes if n.healthy]

    def _primary_node(self) -> QdrantNodeClient:
        nodes = self._healthy_nodes()
        if not nodes:
            raise RuntimeError(
                f"No healthy nodes in Qdrant cluster '{self.config.cluster_id}'"
            )
        return nodes[0]

    def _random_node(self) -> QdrantNodeClient:
        nodes = self._healthy_nodes()
        if not nodes:
            raise RuntimeError(
                f"No healthy nodes in Qdrant cluster '{self.config.cluster_id}'"
            )
        return random.choice(nodes)

    def _maybe_refresh_health(self) -> None:
        if time.monotonic() - self._last_health_sweep > _HEALTH_CHECK_INTERVAL_S:
            self.health_check()

    def _do_search(
        self,
        node: QdrantNodeClient,
        *,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        query_filter: Optional[Any],
        with_payload: bool,
    ) -> list[Any]:
        return node.client().search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=with_payload,
        )

    def _with_retry(self, fn, **kwargs) -> Any:
        """Execute *fn(node, **kwargs)* with exponential backoff and node rotation."""
        last_exc: Optional[Exception] = None
        attempted: set[int] = set()

        for attempt in range(self.config.max_retries + 1):
            node = self._random_node()
            node_id = id(node)

            # Avoid retrying the same node immediately after its failure
            if node_id in attempted and len(self._healthy_nodes()) > 1:
                candidates = [n for n in self._healthy_nodes() if id(n) not in attempted]
                node = candidates[0] if candidates else node

            attempted.add(node_id)
            try:
                return fn(node, **kwargs)
            except Exception as exc:
                last_exc = exc
                node._healthy = False
                if attempt < self.config.max_retries:
                    wait = 2 ** attempt * 0.2
                    logger.warning(
                        "Qdrant request failed on %s (attempt %d/%d): %s — retry in %.1fs",
                        node.node.host, attempt + 1,
                        self.config.max_retries + 1, exc, wait,
                    )
                    time.sleep(wait)

        raise RuntimeError(
            f"Qdrant cluster '{self.config.cluster_id}' request failed "
            f"after {self.config.max_retries + 1} attempts: {last_exc}"
        ) from last_exc
