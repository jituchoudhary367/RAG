"""
api/load_balancer.py

Client-side load balancer for upstream service pools (embedding servers,
reranker endpoints, LLM inference nodes).

Strategies
----------
* Round-robin    — equal distribution across all healthy nodes.
* Least-latency  — always pick the node with the lowest recent p95 latency.
* Weighted       — distribute proportionally to static weights.
* Random         — uniform random selection (good for short-lived connections).
"""

from __future__ import annotations

import logging
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

_LATENCY_WINDOW = 100
_UNHEALTHY_THRESHOLD = 3
_RECOVERY_THRESHOLD = 2


class BalancingStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_LATENCY = "least_latency"
    WEIGHTED = "weighted"
    RANDOM = "random"


@dataclass
class UpstreamNode:
    """Represents a single upstream endpoint."""

    url: str
    weight: float = 1.0
    healthy: bool = True
    _latency_samples: deque = field(
        default_factory=lambda: deque(maxlen=_LATENCY_WINDOW), repr=False
    )
    _consecutive_failures: int = field(default=0, repr=False)
    _consecutive_successes: int = field(default=0, repr=False)
    _total_requests: int = field(default=0, repr=False)
    _total_errors: int = field(default=0, repr=False)

    def record_success(self, latency_s: float) -> None:
        self._latency_samples.append(latency_s)
        self._consecutive_failures = 0
        self._consecutive_successes += 1
        self._total_requests += 1
        if not self.healthy and self._consecutive_successes >= _RECOVERY_THRESHOLD:
            self.healthy = True
            logger.info("Node %s recovered (healthy)", self.url)

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        self._consecutive_successes = 0
        self._total_requests += 1
        self._total_errors += 1
        if self.healthy and self._consecutive_failures >= _UNHEALTHY_THRESHOLD:
            self.healthy = False
            logger.warning(
                "Node %s marked UNHEALTHY after %d consecutive failures",
                self.url, self._consecutive_failures,
            )

    @property
    def p95_latency(self) -> float:
        samples = sorted(self._latency_samples)
        if not samples:
            return 0.0
        idx = max(0, int(len(samples) * 0.95) - 1)
        return samples[idx]

    @property
    def error_rate(self) -> float:
        if self._total_requests == 0:
            return 0.0
        return self._total_errors / self._total_requests

    def stats(self) -> dict:
        return {
            "url": self.url,
            "healthy": self.healthy,
            "p95_latency_ms": round(self.p95_latency * 1000, 2),
            "error_rate": round(self.error_rate, 4),
            "total_requests": self._total_requests,
        }


class LoadBalancer:
    """
    Client-side load balancer for a pool of upstream nodes.

    Thread-safe — all state modifications are protected by an internal lock.

    Args:
        nodes:    Initial list of upstream nodes.
        strategy: Balancing strategy.
    """

    def __init__(
        self,
        nodes: list[UpstreamNode],
        strategy: BalancingStrategy = BalancingStrategy.ROUND_ROBIN,
    ) -> None:
        if not nodes:
            raise ValueError("LoadBalancer requires at least one node")
        self.strategy = strategy
        self._nodes = list(nodes)
        self._lock = threading.Lock()
        self._rr_index = 0

    def pick(self) -> UpstreamNode:
        """
        Select the next upstream node per the configured strategy.

        Raises:
            RuntimeError: When no healthy nodes are available.
        """
        with self._lock:
            healthy = [n for n in self._nodes if n.healthy]
            if not healthy:
                raise RuntimeError("No healthy upstream nodes available")

            if self.strategy == BalancingStrategy.ROUND_ROBIN:
                return self._round_robin(healthy)
            elif self.strategy == BalancingStrategy.LEAST_LATENCY:
                return min(healthy, key=lambda n: n.p95_latency)
            elif self.strategy == BalancingStrategy.WEIGHTED:
                return self._weighted(healthy)
            else:
                return random.choice(healthy)

    def record_result(self, node: UpstreamNode, latency_s: float, success: bool) -> None:
        with self._lock:
            if success:
                node.record_success(latency_s)
            else:
                node.record_failure()

    def add_node(self, node: UpstreamNode) -> None:
        with self._lock:
            if any(n.url == node.url for n in self._nodes):
                return
            self._nodes.append(node)
            logger.info("Added node %s to pool", node.url)

    def remove_node(self, url: str) -> None:
        with self._lock:
            self._nodes = [n for n in self._nodes if n.url != url]
            logger.info("Removed node %s from pool", url)

    def mark_unhealthy(self, url: str) -> None:
        with self._lock:
            for n in self._nodes:
                if n.url == url:
                    n.healthy = False
                    logger.warning("Manually marked %s unhealthy", url)

    def mark_healthy(self, url: str) -> None:
        with self._lock:
            for n in self._nodes:
                if n.url == url:
                    n.healthy = True
                    n._consecutive_failures = 0
                    logger.info("Manually marked %s healthy", url)

    def pool_stats(self) -> list[dict]:
        with self._lock:
            return [n.stats() for n in self._nodes]

    def healthy_count(self) -> int:
        with self._lock:
            return sum(1 for n in self._nodes if n.healthy)

    def _round_robin(self, healthy: list[UpstreamNode]) -> UpstreamNode:
        node = healthy[self._rr_index % len(healthy)]
        self._rr_index = (self._rr_index + 1) % len(healthy)
        return node

    @staticmethod
    def _weighted(healthy: list[UpstreamNode]) -> UpstreamNode:
        total = sum(n.weight for n in healthy)
        r = random.uniform(0, total)
        cumulative = 0.0
        for node in healthy:
            cumulative += node.weight
            if r <= cumulative:
                return node
        return healthy[-1]
