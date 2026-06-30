"""
Index Manager
=============
Manages the full lifecycle of one or more vector store indexes:

  • Store registration and routing (dev → Qdrant, prod → Weaviate/Milvus/Pinecone)
  • Per-collection / per-namespace health monitoring
  • Index rebuild (full re-index of all documents from scratch)
  • Cross-store migration (copy vectors from one backend to another)
  • Index snapshot manifest (tracks what is in each store)
  • Graceful shutdown / connection teardown

Typical usage
-------------
::

    manager = IndexManager()
    manager.register("dev",  QdrantStore(QdrantConfig(in_memory=True)))
    manager.register("prod", WeaviateStore(WeaviateConfig(url="…")))
    manager.set_active("prod")

    indexer = DocumentIndexer(chunker, embedder, manager.active_store)
    indexer.index_batch(docs)

    print(manager.stats())
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Registry entry
# ------------------------------------------------------------------

@dataclass
class StoreRegistration:
    alias: str
    store: Any                          # duck-typed vector store
    backend: str                        # "qdrant" | "weaviate" | "milvus" | "pinecone"
    description: str = ""
    registered_at: float = field(default_factory=time.time)
    is_active: bool = False


# ------------------------------------------------------------------
# Snapshot manifest
# ------------------------------------------------------------------

@dataclass
class IndexManifestEntry:
    doc_id: str
    parent_doc: str
    content_hash: str
    chunk_count: int
    indexed_at: float
    store_alias: str
    embedding_model: str = ""


@dataclass
class IndexManifest:
    entries: list[IndexManifestEntry] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

    def add(self, entry: IndexManifestEntry) -> None:
        # Remove stale entry for same doc_id + store_alias if it exists
        self.entries = [
            e for e in self.entries
            if not (e.doc_id == entry.doc_id and e.store_alias == entry.store_alias)
        ]
        self.entries.append(entry)
        self.last_updated = time.time()

    def remove(self, doc_id: str, store_alias: Optional[str] = None) -> int:
        before = len(self.entries)
        self.entries = [
            e for e in self.entries
            if not (
                e.doc_id == doc_id
                and (store_alias is None or e.store_alias == store_alias)
            )
        ]
        return before - len(self.entries)

    def hashes_for_store(self, store_alias: str) -> list[str]:
        return [e.content_hash for e in self.entries if e.store_alias == store_alias]

    def to_dict(self) -> dict:
        return {
            "last_updated": self.last_updated,
            "entries": [asdict(e) for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IndexManifest":
        entries = [IndexManifestEntry(**e) for e in data.get("entries", [])]
        obj = cls(entries=entries)
        obj.last_updated = data.get("last_updated", time.time())
        return obj

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Manifest saved to '%s' (%d entries).", p, len(self.entries))

    @classmethod
    def load(cls, path: str | Path) -> "IndexManifest":
        p = Path(path)
        if not p.exists():
            logger.debug("No manifest at '%s' – starting fresh.", p)
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class IndexManager:
    """
    Lifecycle and routing manager for one or more vector stores.

    Parameters
    ----------
    manifest_path:
        Optional path for persisting the index manifest across runs.
    """

    def __init__(self, manifest_path: Optional[str | Path] = None) -> None:
        self._stores: dict[str, StoreRegistration] = {}
        self._active_alias: Optional[str] = None
        self.manifest_path = manifest_path
        self.manifest = (
            IndexManifest.load(manifest_path)
            if manifest_path and Path(manifest_path).exists()
            else IndexManifest()
        )

    # ------------------------------------------------------------------
    # Store registration
    # ------------------------------------------------------------------

    def register(
        self,
        alias: str,
        store: Any,
        backend: str = "unknown",
        description: str = "",
    ) -> None:
        """Register a vector store under an alias."""
        self._stores[alias] = StoreRegistration(
            alias=alias,
            store=store,
            backend=backend,
            description=description,
        )
        logger.info("Registered vector store '%s' (backend=%s).", alias, backend)

    def unregister(self, alias: str) -> None:
        if alias == self._active_alias:
            self._active_alias = None
        self._stores.pop(alias, None)

    # ------------------------------------------------------------------
    # Active store management
    # ------------------------------------------------------------------

    def set_active(self, alias: str) -> None:
        if alias not in self._stores:
            raise KeyError(f"No store registered as '{alias}'.")
        for reg in self._stores.values():
            reg.is_active = False
        self._stores[alias].is_active = True
        self._active_alias = alias
        logger.info("Active vector store set to '%s'.", alias)

    @property
    def active_store(self) -> Any:
        if not self._active_alias:
            raise RuntimeError(
                "No active vector store. Call set_active(alias) first."
            )
        return self._stores[self._active_alias].store

    def get_store(self, alias: str) -> Any:
        if alias not in self._stores:
            raise KeyError(f"Store '{alias}' not registered.")
        return self._stores[alias].store

    # ------------------------------------------------------------------
    # Manifest helpers
    # ------------------------------------------------------------------

    def record_indexed(
        self,
        doc_id: str,
        parent_doc: str,
        content_hash: str,
        chunk_count: int,
        embedding_model: str = "",
        store_alias: Optional[str] = None,
    ) -> None:
        alias = store_alias or self._active_alias or "unknown"
        entry = IndexManifestEntry(
            doc_id=doc_id,
            parent_doc=parent_doc,
            content_hash=content_hash,
            chunk_count=chunk_count,
            indexed_at=time.time(),
            store_alias=alias,
            embedding_model=embedding_model,
        )
        self.manifest.add(entry)
        if self.manifest_path:
            self.manifest.save(self.manifest_path)

    def is_indexed(self, content_hash: str, store_alias: Optional[str] = None) -> bool:
        alias = store_alias or self._active_alias
        for entry in self.manifest.entries:
            if entry.content_hash == content_hash:
                if alias is None or entry.store_alias == alias:
                    return True
        return False

    def get_indexed_hashes(self, store_alias: Optional[str] = None) -> list[str]:
        alias = store_alias or self._active_alias
        return self.manifest.hashes_for_store(alias) if alias else []

    def delete_from_manifest(self, doc_id: str, store_alias: Optional[str] = None) -> int:
        count = self.manifest.remove(doc_id, store_alias)
        if self.manifest_path:
            self.manifest.save(self.manifest_path)
        return count

    # ------------------------------------------------------------------
    # Health monitoring
    # ------------------------------------------------------------------

    def health_check(self, alias: Optional[str] = None) -> dict[str, bool]:
        """
        Run health checks on one or all registered stores.
        Returns ``{alias: is_healthy}``.
        """
        targets = [alias] if alias else list(self._stores)
        results: dict[str, bool] = {}
        for a in targets:
            store = self._stores[a].store
            fn = getattr(store, "health_check", None)
            if fn:
                results[a] = bool(fn())
            else:
                results[a] = True   # unknown → assume healthy
        return results

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self, alias: Optional[str] = None) -> dict:
        """Collect stats from one or all stores."""
        targets = [alias] if alias else list(self._stores)
        output: dict[str, Any] = {}
        for a in targets:
            store = self._stores[a].store
            fn = getattr(store, "collection_stats", None) \
                 or getattr(store, "index_stats", None)
            try:
                output[a] = fn() if fn else {"error": "stats not supported"}
            except Exception as exc:
                output[a] = {"error": str(exc)}
        return output

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def migrate(
        self,
        source_alias: str,
        target_alias: str,
        chunker: Any,
        embedder: Any,
        docs: list[Any],
        progress_callback: Optional[Any] = None,
    ) -> dict:
        """
        Re-chunk, re-embed, and upsert all documents into the target store.
        The source store is not touched.

        Returns a summary dict with counts.
        """
        from indexing.indexing.document_indexer import DocumentIndexer, IndexerConfig

        target = self.get_store(target_alias)
        cfg = IndexerConfig(
            skip_existing=False,
            progress_callback=progress_callback,
        )
        indexer = DocumentIndexer(chunker, embedder, target, cfg)
        report = indexer.index_batch(docs)
        logger.info(
            "Migration %s → %s complete. %s",
            source_alias, target_alias, report.summary(),
        )
        return {
            "source": source_alias,
            "target": target_alias,
            "indexed": report.indexed,
            "failed": report.failed,
            "total_chunks": report.total_chunks,
        }

    # ------------------------------------------------------------------
    # Listing / iteration
    # ------------------------------------------------------------------

    def list_stores(self) -> list[dict]:
        return [
            {
                "alias": r.alias,
                "backend": r.backend,
                "description": r.description,
                "is_active": r.is_active,
                "registered_at": r.registered_at,
            }
            for r in self._stores.values()
        ]

    def __iter__(self) -> Iterator[str]:
        return iter(self._stores)

    def __len__(self) -> int:
        return len(self._stores)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Close all store connections gracefully."""
        for alias, reg in self._stores.items():
            for method_name in ("disconnect", "close", "_client"):
                m = getattr(reg.store, method_name, None)
                if callable(m):
                    try:
                        m()
                        logger.debug("Disconnected store '%s'.", alias)
                    except Exception as exc:
                        logger.warning("Error disconnecting store '%s': %s", alias, exc)
                    break
        if self.manifest_path:
            self.manifest.save(self.manifest_path)
        logger.info("IndexManager shut down.")
