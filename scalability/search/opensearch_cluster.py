"""
search/opensearch_cluster.py

Production OpenSearch cluster client with connection pooling,
sniffing, index lifecycle management, and retry logic.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from scalability.schemas.cluster_config import (
    ClusterStatus,
    NodeHealth,
    OpenSearchClusterConfig,
)

logger = logging.getLogger(__name__)


class OpenSearchClusterClient:
    """
    Wraps the opensearch-py client for a multi-node production cluster.

    Features
    --------
    * Auto-sniffing for node discovery on start and failure.
    * Per-request retry with configurable backoff.
    * Index lifecycle: create, health-check, and bulk-index helpers.
    * Scroll-based bulk retrieval for large result sets.

    Args:
        config: Cluster configuration object.
    """

    def __init__(self, config: OpenSearchClusterConfig) -> None:
        self.config = config
        self._client: Any = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._connect()
        return self._client

    def _connect(self) -> Any:
        try:
            from opensearchpy import OpenSearch, RequestsHttpConnection  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "opensearch-py is not installed. pip install opensearch-py"
            ) from exc

        hosts = [
            {
                "host": n.host,
                "port": n.port,
                "scheme": n.scheme,
            }
            for n in self.config.nodes
        ]

        kwargs: dict[str, Any] = {
            "hosts": hosts,
            "use_ssl": any(n.scheme == "https" for n in self.config.nodes),
            "verify_certs": all(n.verify_certs for n in self.config.nodes),
            "connection_class": RequestsHttpConnection,
            "timeout": self.config.request_timeout_s,
            "max_retries": self.config.max_retries,
            "retry_on_timeout": True,
            "sniff_on_start": self.config.sniff_on_start,
            "sniff_on_connection_fail": self.config.sniff_on_failure,
        }

        # Credentials — use first node's credentials (assumed uniform)
        first = self.config.nodes[0]
        if first.username and first.password:
            kwargs["http_auth"] = (first.username, first.password)

        client = OpenSearch(**kwargs)
        logger.info(
            "Connected to OpenSearch cluster '%s' (%d nodes)",
            self.config.cluster_id,
            len(self.config.nodes),
        )
        return client

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def create_index(
        self,
        index_name: str,
        mappings: dict[str, Any],
        settings: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Create an index with custom mappings and cluster-level settings.

        Idempotent — skips creation if the index already exists.
        """
        if self.client.indices.exists(index=index_name):
            logger.debug("Index '%s' already exists; skipping creation", index_name)
            return

        body: dict[str, Any] = {
            "mappings": mappings,
            "settings": {
                "number_of_shards": self.config.index_shards,
                "number_of_replicas": self.config.index_replicas,
                **(settings or {}),
            },
        }
        self.client.indices.create(index=index_name, body=body)
        logger.info(
            "Created index '%s' (shards=%d replicas=%d)",
            index_name,
            self.config.index_shards,
            self.config.index_replicas,
        )

    def delete_index(self, index_name: str, ignore_missing: bool = True) -> None:
        ignore = [404] if ignore_missing else []
        self.client.indices.delete(index=index_name, ignore=ignore)
        logger.info("Deleted index '%s'", index_name)

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    def bulk_index(
        self,
        index_name: str,
        documents: list[dict[str, Any]],
        id_field: str = "id",
        chunk_size: int = 500,
    ) -> dict[str, int]:
        """
        Bulk index documents using the helpers API.

        Args:
            index_name: Target index.
            documents:  List of document dicts. Each must contain ``id_field``.
            id_field:   Key used as the document ``_id``.
            chunk_size: Documents per bulk request.

        Returns:
            Dict with ``success`` and ``failed`` counts.
        """
        try:
            from opensearchpy.helpers import bulk, BulkIndexError  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "opensearch-py is not installed. pip install opensearch-py"
            ) from exc

        actions = [
            {
                "_index": index_name,
                "_id": doc.get(id_field),
                "_source": doc,
            }
            for doc in documents
        ]

        total_success = 0
        total_failed = 0

        for i in range(0, len(actions), chunk_size):
            batch = actions[i : i + chunk_size]
            try:
                success, errors = bulk(
                    self.client,
                    batch,
                    raise_on_error=False,
                    request_timeout=self.config.request_timeout_s,
                )
                total_success += success
                total_failed += len(errors)
                if errors:
                    logger.warning(
                        "Bulk index batch %d: %d failed items",
                        i // chunk_size,
                        len(errors),
                    )
            except Exception as exc:
                logger.error("Bulk index batch %d failed: %s", i // chunk_size, exc)
                total_failed += len(batch)

        logger.info(
            "Bulk index '%s': success=%d failed=%d",
            index_name, total_success, total_failed,
        )
        return {"success": total_success, "failed": total_failed}

    def search(
        self,
        index_name: str,
        query: dict[str, Any],
        size: int = 10,
        source_fields: Optional[list[str]] = None,
        timeout_s: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Execute a DSL search query.

        Args:
            index_name:    Target index.
            query:         OpenSearch DSL query body.
            size:          Maximum number of hits to return.
            source_fields: Fields to include in ``_source``; None = all.
            timeout_s:     Per-request timeout override.

        Returns:
            List of hit ``_source`` dicts, with ``_score`` and ``_id`` injected.
        """
        body: dict[str, Any] = {"query": query, "size": size}
        if source_fields:
            body["_source"] = source_fields

        response = self.client.search(
            index=index_name,
            body=body,
            request_timeout=timeout_s or self.config.request_timeout_s,
        )
        hits = response.get("hits", {}).get("hits", [])
        results = []
        for hit in hits:
            doc = hit.get("_source", {})
            doc["_id"] = hit["_id"]
            doc["_score"] = hit.get("_score")
            results.append(doc)
        return results

    def scroll_search(
        self,
        index_name: str,
        query: dict[str, Any],
        scroll: str = "2m",
        batch_size: int = 1000,
    ):
        """
        Yield all documents matching *query* using the scroll API.

        Suitable for full-index exports and large batch processing.
        Automatically clears the scroll context on completion or error.
        """
        response = self.client.search(
            index=index_name,
            body={**query, "size": batch_size},
            scroll=scroll,
        )
        scroll_id = response["_scroll_id"]

        try:
            while True:
                hits = response.get("hits", {}).get("hits", [])
                if not hits:
                    break
                for hit in hits:
                    doc = hit.get("_source", {})
                    doc["_id"] = hit["_id"]
                    doc["_score"] = hit.get("_score")
                    yield doc
                response = self.client.scroll(scroll_id=scroll_id, scroll=scroll)
                scroll_id = response["_scroll_id"]
        finally:
            try:
                self.client.clear_scroll(scroll_id=scroll_id)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_check(self) -> list[NodeHealth]:
        """Query cluster health and return per-node status."""
        results: list[NodeHealth] = []
        try:
            cluster_health = self.client.cluster.health()
            status_map = {
                "green": ClusterStatus.HEALTHY,
                "yellow": ClusterStatus.DEGRADED,
                "red": ClusterStatus.UNHEALTHY,
            }
            overall = status_map.get(
                cluster_health.get("status", "unknown"),
                ClusterStatus.UNKNOWN,
            )
            for node in self.config.nodes:
                results.append(
                    NodeHealth(
                        node_id=f"{node.host}:{node.port}",
                        host=node.host,
                        status=overall,
                    )
                )
        except Exception as exc:
            logger.error("OpenSearch health check failed: %s", exc)
            for node in self.config.nodes:
                results.append(
                    NodeHealth(
                        node_id=f"{node.host}:{node.port}",
                        host=node.host,
                        status=ClusterStatus.UNHEALTHY,
                        error=str(exc),
                    )
                )
        return results

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
