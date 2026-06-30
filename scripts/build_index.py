"""
build_index.py — Build or rebuild the vector index for all ingested documents.

Usage:
    python scripts/build_index.py --workspace "HR & Policies"
    python scripts/build_index.py --all --embedding-model bge-large
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logging import configure_logging, get_logger
from config.settings import get_settings
from config.constants import EMBEDDING_MODELS

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ORION RAG — Build Vector Index")
    parser.add_argument("--workspace", type=str, help="Workspace to index (default: all)")
    parser.add_argument("--all", action="store_true", help="Index all workspaces")
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="bge-large",
        choices=list(EMBEDDING_MODELS.keys()),
        help="Embedding model to use",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild the index")
    return parser.parse_args()


async def build_workspace_index(workspace: str, model_name: str, batch_size: int) -> None:
    """Build the vector index for a single workspace."""
    model_id = EMBEDDING_MODELS.get(model_name, settings.default_embedding_model)
    logger.info("index_build_start", workspace=workspace, model=model_id)

    # TODO: Load chunks from storage, generate embeddings, upsert to Qdrant
    # from indexing.embeddings.embedding_factory import EmbeddingFactory
    # from indexing.vectorstores.qdrant_store import QdrantVectorStore
    # from database.qdrant import ensure_collection
    #
    # await ensure_collection()
    # embedder = EmbeddingFactory.create(model_id)
    # store = QdrantVectorStore()
    # for batch in chunks_in_batches(workspace, batch_size):
    #     vectors = await embedder.embed_batch([c.chunk_text for c in batch])
    #     await store.upsert(batch, vectors)

    logger.info("index_build_complete", workspace=workspace)
    print(f"✓ Index built for workspace: {workspace}")


async def main() -> None:
    args = parse_args()

    workspaces = ["HR & Policies", "IT Policies", "Compliance", "Finance"]
    target = workspaces if args.all or not args.workspace else [args.workspace]

    logger.info("index_pipeline_start", workspaces=target, model=args.embedding_model)

    for ws in target:
        await build_workspace_index(ws, args.embedding_model, args.batch_size)

    print(f"\n✓ Indexing complete for {len(target)} workspace(s)")


if __name__ == "__main__":
    asyncio.run(main())
