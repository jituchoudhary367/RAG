"""
Trace Exporter
==============
Fan-out exporter that sends a single :class:`TraceRecord` to every
registered tracing backend simultaneously.

Backends are fired in parallel threads so a slow or failing backend
(e.g., Langfuse network timeout) does not block the pipeline or affect
other backends.

Features
--------
  • Thread-pool fan-out (configurable workers)
  • Per-backend error isolation with structured logging
  • Sync flush / async-friendly interface
  • Dead-letter queue for failed exports (optional in-memory buffer)
  • Backend health state tracking (auto-disable after N consecutive failures)
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

from observability.schemas.trace_record import TraceRecord


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class TraceExporterConfig:
    max_workers: int = 4
    export_timeout_seconds: float = 10.0
    max_consecutive_failures: int = 5    # disable backend after N failures
    dlq_max_size: int = 1000             # dead-letter queue max records
    retry_on_failure: bool = True
    max_retries: int = 2
    retry_backoff_base: float = 0.5


# ------------------------------------------------------------------
# Backend wrapper
# ------------------------------------------------------------------

@dataclass
class _BackendState:
    name: str
    fn: Callable[[TraceRecord], None]
    enabled: bool = True
    consecutive_failures: int = 0
    total_success: int = 0
    total_failure: int = 0
    last_error: str = ""


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class TraceExporter:
    """
    Fan-out exporter: sends a TraceRecord to all registered backends.

    Usage
    -----
    ::

        exporter = TraceExporter()
        exporter.register("langfuse",   langfuse_tracer.trace)
        exporter.register("phoenix",    phoenix_tracer.trace)
        exporter.register("langsmith",  langsmith_tracer.trace)

        exporter.export(record)
        exporter.shutdown()
    """

    def __init__(self, config: Optional[TraceExporterConfig] = None) -> None:
        self.cfg = config or TraceExporterConfig()
        self._backends: dict[str, _BackendState] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self.cfg.max_workers,
            thread_name_prefix="trace-exporter",
        )
        self._dlq: list[tuple[str, TraceRecord]] = []   # (backend_name, record)
        self._dlq_lock = threading.Lock()

    # ------------------------------------------------------------------
    def register(self, name: str, fn: Callable[[TraceRecord], None]) -> None:
        """Register a backend export function."""
        self._backends[name] = _BackendState(name=name, fn=fn)
        logger.info("TraceExporter: registered backend '%s'.", name)

    def unregister(self, name: str) -> None:
        self._backends.pop(name, None)

    def enable(self, name: str) -> None:
        if name in self._backends:
            self._backends[name].enabled = True
            self._backends[name].consecutive_failures = 0

    def disable(self, name: str) -> None:
        if name in self._backends:
            self._backends[name].enabled = False

    # ------------------------------------------------------------------
    def export(self, record: TraceRecord) -> dict[str, bool]:
        """
        Send ``record`` to all enabled backends in parallel.

        Returns
        -------
        dict[backend_name → success]
        """
        active = {n: b for n, b in self._backends.items() if b.enabled}
        if not active:
            return {}

        futures: dict[Future, str] = {}
        for name, backend in active.items():
            fut = self._executor.submit(self._call_with_retry, backend, record)
            futures[fut] = name

        results: dict[str, bool] = {}
        for fut in as_completed(futures, timeout=self.cfg.export_timeout_seconds):
            name = futures[fut]
            try:
                success = fut.result()
                results[name] = success
            except Exception as exc:
                logger.error("Backend '%s' export raised: %s", name, exc)
                results[name] = False

        return results

    def export_batch(self, records: list[TraceRecord]) -> None:
        """Export a list of records sequentially (used for DLQ replay)."""
        for record in records:
            self.export(record)

    # ------------------------------------------------------------------
    def flush_dlq(self) -> int:
        """
        Retry all records in the dead-letter queue.
        Returns number of records successfully re-exported.
        """
        with self._dlq_lock:
            pending = list(self._dlq)
            self._dlq.clear()

        replayed = 0
        for backend_name, record in pending:
            backend = self._backends.get(backend_name)
            if not backend or not backend.enabled:
                continue
            success = self._call_with_retry(backend, record)
            if success:
                replayed += 1
            else:
                with self._dlq_lock:
                    if len(self._dlq) < self.cfg.dlq_max_size:
                        self._dlq.append((backend_name, record))

        logger.info("DLQ flush: %d/%d records re-exported.", replayed, len(pending))
        return replayed

    # ------------------------------------------------------------------
    def health(self) -> dict[str, dict]:
        """Return per-backend health statistics."""
        return {
            name: {
                "enabled":               b.enabled,
                "consecutive_failures":  b.consecutive_failures,
                "total_success":         b.total_success,
                "total_failure":         b.total_failure,
                "last_error":            b.last_error,
            }
            for name, b in self._backends.items()
        }

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
        logger.info("TraceExporter shut down.")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_with_retry(
        self, backend: _BackendState, record: TraceRecord
    ) -> bool:
        cfg = self.cfg
        last_exc: Optional[Exception] = None

        attempts = cfg.max_retries + 1 if cfg.retry_on_failure else 1
        for attempt in range(attempts):
            try:
                backend.fn(record)
                backend.total_success  += 1
                backend.consecutive_failures = 0
                return True
            except Exception as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    time.sleep(cfg.retry_backoff_base * (2 ** attempt))

        # All retries exhausted
        backend.total_failure         += 1
        backend.consecutive_failures  += 1
        backend.last_error             = str(last_exc)

        logger.warning(
            "Backend '%s' failed after %d attempt(s): %s",
            backend.name, attempts, last_exc,
        )

        if backend.consecutive_failures >= cfg.max_consecutive_failures:
            backend.enabled = False
            logger.error(
                "Backend '%s' auto-disabled after %d consecutive failures.",
                backend.name, backend.consecutive_failures,
            )

        # Add to DLQ
        with self._dlq_lock:
            if len(self._dlq) < cfg.dlq_max_size:
                self._dlq.append((backend.name, record))

        return False
