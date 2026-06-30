"""
workers/task_dispatcher.py

Routes incoming RAG tasks to either Celery (CPU-bound, durable) or
Ray (GPU-bound, latency-sensitive) based on task type and worker config.
"""

from __future__ import annotations

import logging
from enum import Enum
from functools import lru_cache
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TaskBackend(str, Enum):
    CELERY = "celery"
    RAY = "ray"


class TaskDispatcher:
    """
    Routes tasks to the appropriate distributed backend.

    Routing rules
    -------------
    * ``embed`` tasks → **Ray** (GPU actors, low latency).
    * ``rerank`` tasks → **Ray** (GPU actors, low latency).
    * ``process_document`` tasks → **Celery** (durable, retryable, audit trail).
    * ``confidence`` tasks → **Celery** (lightweight CPU, needs result store).

    Args:
        celery_app:  Configured Celery application instance.
        ray_config:  Ray cluster config (initialises Ray lazily on first GPU task).
        default_backend: Fallback backend when a task type has no explicit rule.
    """

    _ROUTING: dict[str, TaskBackend] = {
        "embed": TaskBackend.RAY,
        "rerank": TaskBackend.RAY,
        "process_document": TaskBackend.CELERY,
        "confidence": TaskBackend.CELERY,
        "batch_embed": TaskBackend.RAY,
    }

    def __init__(
        self,
        celery_app: Any,
        ray_config: Optional[Any] = None,
        default_backend: TaskBackend = TaskBackend.CELERY,
    ) -> None:
        self.celery_app = celery_app
        self.ray_config = ray_config
        self.default_backend = default_backend
        self._embedding_actor: Any = None
        self._reranker_actor: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def dispatch(
        self,
        task_type: str,
        payload: dict[str, Any],
        backend: Optional[TaskBackend] = None,
        celery_queue: str = "default",
    ) -> Any:
        """
        Dispatch a task to the appropriate backend.

        Args:
            task_type:     Logical task name (see ``_ROUTING``).
            payload:       Task payload dict.
            backend:       Override automatic backend selection.
            celery_queue:  Target Celery queue name.

        Returns:
            For Celery: an ``AsyncResult`` (or ``None`` on enqueue failure).
            For Ray:    A Ray ``ObjectRef`` or the synchronous result.
        """
        resolved = backend or self._ROUTING.get(task_type, self.default_backend)

        logger.info(
            "Dispatching task '%s' → backend=%s", task_type, resolved.value
        )

        if resolved == TaskBackend.CELERY:
            return self._dispatch_celery(task_type, payload, celery_queue)
        elif resolved == TaskBackend.RAY:
            return self._dispatch_ray(task_type, payload)
        else:
            raise ValueError(f"Unknown backend: {resolved!r}")

    def dispatch_batch(
        self,
        task_type: str,
        payloads: list[dict[str, Any]],
        backend: Optional[TaskBackend] = None,
    ) -> list[Any]:
        """Dispatch multiple tasks of the same type."""
        return [self.dispatch(task_type, p, backend=backend) for p in payloads]

    # ------------------------------------------------------------------
    # Celery dispatch
    # ------------------------------------------------------------------

    def _dispatch_celery(
        self, task_type: str, payload: dict[str, Any], queue: str
    ) -> Any:
        task_name = f"rag.{task_type}"
        task = self.celery_app.signature(task_name, kwargs=payload, queue=queue)
        try:
            result = task.apply_async()
            logger.debug("Celery task %s enqueued: id=%s", task_name, result.id)
            return result
        except Exception as exc:
            logger.error("Failed to enqueue Celery task %s: %s", task_name, exc)
            raise

    # ------------------------------------------------------------------
    # Ray dispatch
    # ------------------------------------------------------------------

    def _dispatch_ray(self, task_type: str, payload: dict[str, Any]) -> Any:
        self._ensure_ray()

        if task_type in ("embed", "batch_embed"):
            actor = self._get_embedding_actor()
            texts = payload.get("texts", [])
            return actor.embed.remote(texts)

        elif task_type == "rerank":
            actor = self._get_reranker_actor()
            query = payload.get("query", "")
            passages = payload.get("passages", [])
            return actor.score.remote(query, passages)

        else:
            logger.warning(
                "No Ray handler for task '%s'; falling back to Celery", task_type
            )
            return self._dispatch_celery(task_type, payload, queue="default")

    # ------------------------------------------------------------------
    # Actor management
    # ------------------------------------------------------------------

    def _ensure_ray(self) -> None:
        if self.ray_config is not None:
            from scalability.workers.ray_worker import init_ray
            init_ray(self.ray_config)

    def _get_embedding_actor(self) -> Any:
        if self._embedding_actor is None:
            from scalability.workers.ray_worker import get_embedding_actor
            self._embedding_actor = get_embedding_actor()
            logger.info("EmbeddingActor created")
        return self._embedding_actor

    def _get_reranker_actor(self) -> Any:
        if self._reranker_actor is None:
            from scalability.workers.ray_worker import get_reranker_actor
            self._reranker_actor = get_reranker_actor()
            logger.info("RerankerActor created")
        return self._reranker_actor


@lru_cache(maxsize=1)
def get_rerank_pipeline():
    """Return a singleton rerank pipeline for use inside Celery tasks."""
    from reranking.pipelines.rerank_pipeline import RerankPipeline
    return RerankPipeline()
