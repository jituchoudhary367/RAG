"""
workers/ray_worker.py

Ray-based distributed worker pool for high-throughput, GPU-accelerated
embedding and reranking tasks.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from scalability.schemas.cluster_config import RayConfig

logger = logging.getLogger(__name__)


def init_ray(config: RayConfig) -> None:
    """
    Initialise the Ray runtime from *config*.

    Idempotent — skips initialisation if Ray is already running.
    """
    try:
        import ray  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("ray is not installed. pip install ray[default]") from exc

    if ray.is_initialized():
        logger.debug("Ray already initialised; skipping")
        return

    init_kwargs: dict[str, Any] = {
        "address": config.address if config.address != "auto" else None,
        "dashboard_host": config.dashboard_host,
        "dashboard_port": config.dashboard_port,
    }
    if config.num_cpus is not None:
        init_kwargs["num_cpus"] = config.num_cpus
    if config.num_gpus is not None:
        init_kwargs["num_gpus"] = config.num_gpus
    if config.object_store_memory_bytes is not None:
        init_kwargs["object_store_memory"] = config.object_store_memory_bytes
    if config.runtime_env:
        init_kwargs["runtime_env"] = config.runtime_env

    ray.init(**init_kwargs)
    logger.info(
        "Ray initialised | address=%s cpus=%s gpus=%s",
        config.address, config.num_cpus, config.num_gpus,
    )


def shutdown_ray() -> None:
    """Shut down the Ray runtime gracefully."""
    try:
        import ray
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Ray shut down")
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Remote actors
# ---------------------------------------------------------------------------

def get_embedding_actor(model_name: str = "BAAI/bge-large-en-v1.5", num_gpus: float = 0.5):
    """
    Return a Ray remote :class:`EmbeddingActor` bound to *model_name*.

    The actor is pinned to ``num_gpus`` GPU fraction; set to 0 for CPU.
    """
    import ray  # type: ignore[import]

    @ray.remote(num_gpus=num_gpus)
    class EmbeddingActor:
        """
        Stateful Ray actor that holds a single embedding model in memory.

        Using an actor (rather than a stateless remote function) avoids
        reloading the model on every call, which is critical for GPU workloads.
        """

        def __init__(self, model: str) -> None:
            self._model_name = model
            self._model = None

        def _load(self) -> None:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
            self._model = SentenceTransformer(self._model_name)
            logger.info("EmbeddingActor loaded model: %s", self._model_name)

        def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
            """Return embedding vectors for *texts*."""
            self._load()
            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embeddings.tolist()

        def health(self) -> bool:
            """Return True if the actor and model are ready."""
            self._load()
            return self._model is not None

    return EmbeddingActor.remote(model_name)


def get_reranker_actor(model_name: str = "BAAI/bge-reranker-large", num_gpus: float = 0.5):
    """Return a Ray remote :class:`RerankerActor`."""
    import ray  # type: ignore[import]

    @ray.remote(num_gpus=num_gpus)
    class RerankerActor:
        """Stateful Ray actor for cross-encoder reranking."""

        def __init__(self, model: str) -> None:
            self._model_name = model
            self._reranker = None

        def _load(self) -> None:
            if self._reranker is not None:
                return
            from FlagEmbedding import FlagReranker  # type: ignore[import]
            self._reranker = FlagReranker(self._model_name, use_fp16=True)
            logger.info("RerankerActor loaded model: %s", self._model_name)

        def score(self, query: str, passages: list[str]) -> list[float]:
            """Return raw reranker scores for query–passage pairs."""
            self._load()
            pairs = [[query, p] for p in passages]
            scores = self._reranker.compute_score(pairs)
            if isinstance(scores, float):
                scores = [scores]
            return scores

        def health(self) -> bool:
            self._load()
            return self._reranker is not None

    return RerankerActor.remote(model_name)


# ---------------------------------------------------------------------------
# Parallel batch helpers
# ---------------------------------------------------------------------------

def parallel_embed(
    actor,
    texts: list[str],
    chunk_size: int = 256,
) -> list[list[float]]:
    """
    Split *texts* into chunks and embed them in parallel across Ray tasks.

    Args:
        actor:      An :class:`EmbeddingActor` remote handle.
        texts:      All texts to embed.
        chunk_size: Number of texts per Ray task.

    Returns:
        Flat list of embedding vectors in input order.
    """
    import ray  # type: ignore[import]

    batches = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    futures = [actor.embed.remote(batch) for batch in batches]
    results = ray.get(futures)

    flat: list[list[float]] = []
    for batch_result in results:
        flat.extend(batch_result)
    return flat


def parallel_rerank(
    actor,
    query: str,
    passages: list[str],
    chunk_size: int = 64,
) -> list[float]:
    """
    Rerank *passages* in parallel batches.

    Args:
        actor:      A :class:`RerankerActor` remote handle.
        query:      User query.
        passages:   All passages to score.
        chunk_size: Passages per Ray task.

    Returns:
        Flat list of raw scores in input order.
    """
    import ray  # type: ignore[import]

    batches = [passages[i : i + chunk_size] for i in range(0, len(passages), chunk_size)]
    futures = [actor.score.remote(query, batch) for batch in batches]
    results = ray.get(futures)

    flat: list[float] = []
    for batch_scores in results:
        flat.extend(batch_scores)
    return flat
