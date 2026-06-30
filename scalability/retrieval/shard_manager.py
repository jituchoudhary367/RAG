"""
retrieval/shard_manager.py

Manages logical shard routing for distributed vector collections.

Shard assignment uses consistent hashing so that document-to-shard
mapping is stable across cluster resizes, minimising data movement.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

_VIRTUAL_NODES_PER_SHARD = 150   # virtual nodes on the hash ring per shard


@dataclass
class ShardInfo:
    shard_id: int
    collection_name: str
    node_host: str
    node_port: int
    document_count: int = 0
    is_replica: bool = False
    replica_of: Optional[int] = None


@dataclass
class _RingEntry:
    hash_value: int
    shard_id: int


class ConsistentHashRing:
    """
    Consistent hash ring for stable document-to-shard routing.

    Uses SHA-256 and virtual nodes to distribute documents uniformly
    and minimise reshuffling when shards are added or removed.
    """

    def __init__(self, virtual_nodes: int = _VIRTUAL_NODES_PER_SHARD) -> None:
        self.virtual_nodes = virtual_nodes
        self._ring: list[_RingEntry] = []
        self._shard_ids: set[int] = set()

    def add_shard(self, shard_id: int) -> None:
        """Add a shard (and its virtual nodes) to the ring."""
        if shard_id in self._shard_ids:
            logger.debug("Shard %d already on ring; skipping", shard_id)
            return
        for vn in range(self.virtual_nodes):
            key = f"shard-{shard_id}-vn-{vn}".encode()
            h = int(hashlib.sha256(key).hexdigest(), 16)
            self._ring.append(_RingEntry(hash_value=h, shard_id=shard_id))
        self._ring.sort(key=lambda e: e.hash_value)
        self._shard_ids.add(shard_id)
        logger.debug("Added shard %d to hash ring (%d virtual nodes)", shard_id, self.virtual_nodes)

    def remove_shard(self, shard_id: int) -> None:
        """Remove a shard from the ring (re-routes its documents to neighbours)."""
        self._ring = [e for e in self._ring if e.shard_id != shard_id]
        self._shard_ids.discard(shard_id)
        logger.info("Removed shard %d from hash ring", shard_id)

    def get_shard(self, document_id: str) -> int:
        """Return the shard responsible for *document_id*."""
        if not self._ring:
            raise RuntimeError("Hash ring is empty — no shards registered")
        h = int(hashlib.sha256(document_id.encode()).hexdigest(), 16)
        # Binary search for the first ring entry >= h
        lo, hi = 0, len(self._ring)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._ring[mid].hash_value < h:
                lo = mid + 1
            else:
                hi = mid
        # Wrap around
        idx = lo % len(self._ring)
        return self._ring[idx].shard_id

    @property
    def shard_ids(self) -> list[int]:
        return sorted(self._shard_ids)


class ShardManager:
    """
    Manages shard metadata, routing, and rebalancing for a collection.

    Args:
        collection_name:  The Qdrant collection this manager covers.
        total_shards:     Total logical shard count.
        replication_factor: Number of replicas per shard (including primary).
    """

    def __init__(
        self,
        collection_name: str,
        total_shards: int = 6,
        replication_factor: int = 3,
    ) -> None:
        if total_shards < 1:
            raise ValueError(f"total_shards must be >= 1, got {total_shards}")
        if replication_factor < 1:
            raise ValueError(f"replication_factor must be >= 1, got {replication_factor}")

        self.collection_name = collection_name
        self.total_shards = total_shards
        self.replication_factor = replication_factor
        self._ring = ConsistentHashRing()
        self._shards: dict[int, ShardInfo] = {}

        # Initialise ring with default shard IDs
        for shard_id in range(total_shards):
            self._ring.add_shard(shard_id)

    # ------------------------------------------------------------------
    # Shard registration
    # ------------------------------------------------------------------

    def register_shard(self, shard: ShardInfo) -> None:
        """Register a shard's location metadata."""
        self._shards[shard.shard_id] = shard
        if not shard.is_replica:
            self._ring.add_shard(shard.shard_id)
        logger.info(
            "Registered shard %d → %s:%d (replica=%s)",
            shard.shard_id, shard.node_host, shard.node_port, shard.is_replica,
        )

    def deregister_shard(self, shard_id: int) -> None:
        """Remove a shard from routing (e.g. during rebalance)."""
        self._ring.remove_shard(shard_id)
        self._shards.pop(shard_id, None)
        logger.warning("Shard %d deregistered from ShardManager", shard_id)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_document(self, document_id: str) -> ShardInfo:
        """
        Return the primary shard responsible for *document_id*.

        Raises:
            KeyError: If the resolved shard has no registered metadata.
        """
        shard_id = self._ring.get_shard(document_id)
        if shard_id not in self._shards:
            raise KeyError(
                f"Shard {shard_id} resolved for document '{document_id}' "
                "but has no registered metadata"
            )
        return self._shards[shard_id]

    def route_batch(self, document_ids: list[str]) -> dict[int, list[str]]:
        """
        Group *document_ids* by their target shard.

        Returns:
            Mapping of shard_id → list of document IDs.
        """
        shard_map: dict[int, list[str]] = {}
        for doc_id in document_ids:
            shard_id = self._ring.get_shard(doc_id)
            shard_map.setdefault(shard_id, []).append(doc_id)
        logger.debug(
            "Routed %d documents across %d shards",
            len(document_ids), len(shard_map),
        )
        return shard_map

    def replicas_for_shard(self, shard_id: int) -> list[ShardInfo]:
        """Return all replica ShardInfo objects for a given primary shard."""
        return [
            s for s in self._shards.values()
            if s.is_replica and s.replica_of == shard_id
        ]

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def shard_distribution(self) -> dict[int, int]:
        """Return document_count per shard for load monitoring."""
        return {sid: s.document_count for sid, s in self._shards.items()}

    def is_balanced(self, imbalance_threshold: float = 0.25) -> bool:
        """
        Return True when no shard deviates from the mean count by more
        than *imbalance_threshold* (as a fraction of the mean).
        """
        counts = list(self.shard_distribution().values())
        if not counts or len(set(counts)) == 1:
            return True
        mean = sum(counts) / len(counts)
        if mean == 0:
            return True
        max_dev = max(abs(c - mean) / mean for c in counts)
        balanced = max_dev <= imbalance_threshold
        if not balanced:
            logger.warning(
                "Shard imbalance detected: max deviation %.1f%% > threshold %.1f%%",
                max_dev * 100, imbalance_threshold * 100,
            )
        return balanced
