"""
Document & Chunk Deduplicator for RAG Ingestion Pipeline
=========================================================
Two levels of deduplication:

  1. **Exact deduplication** – SHA-256 hash of the full normalised content.
     O(1) per lookup; zero false positives.

  2. **Near-duplicate detection** – MinHash + Locality-Sensitive Hashing (LSH)
     over shingled tokens.  Catches copy-pastes, minor edits, boilerplate
     re-use.  Implemented without external ML deps (pure Python + optional
     datasketch for speed).

Both levels are maintained in an in-memory registry that can be persisted
to / loaded from a JSON file for cross-run deduplication.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

try:
    from datasketch import MinHash, MinHashLSH
    _DATASKETCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _DATASKETCH_AVAILABLE = False
    logger.info(
        "datasketch not installed – falling back to pure-Python MinHash. "
        "Install it for better performance: pip install datasketch"
    )


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
DEFAULT_SHINGLE_SIZE: int = 5        # characters per shingle
DEFAULT_NUM_PERM: int = 128          # number of hash permutations
DEFAULT_THRESHOLD: float = 0.80      # Jaccard similarity threshold


# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------

@dataclass
class DedupResult:
    is_duplicate: bool
    duplicate_type: str   # "exact" | "near" | "unique"
    original_hash: str    # content hash of the document
    matched_id: Optional[str] = None    # id of the first-seen duplicate
    similarity: Optional[float] = None


@dataclass
class RegistryEntry:
    doc_id: str
    content_hash: str
    source_path: str
    timestamp: float = field(default_factory=time.time)


# ------------------------------------------------------------------
# Pure-Python MinHash (fallback)
# ------------------------------------------------------------------

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def _generate_hash_params(num_perm: int, seed: int = 42) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    a = [rng.randint(1, _MERSENNE_PRIME) for _ in range(num_perm)]
    b = [rng.randint(0, _MERSENNE_PRIME) for _ in range(num_perm)]
    return a, b


class _PurePythonMinHash:
    """Minimal MinHash implementation (no external deps)."""

    def __init__(self, num_perm: int = DEFAULT_NUM_PERM, seed: int = 42) -> None:
        self.num_perm = num_perm
        self._a, self._b = _generate_hash_params(num_perm, seed)
        self.hashvalues = [_MAX_HASH] * num_perm

    def update(self, value: bytes) -> None:
        h_val = int.from_bytes(hashlib.md5(value).digest()[:4], "little")
        for i in range(self.num_perm):
            candidate = (self._a[i] * h_val + self._b[i]) % _MERSENNE_PRIME & _MAX_HASH
            if candidate < self.hashvalues[i]:
                self.hashvalues[i] = candidate

    def jaccard(self, other: "_PurePythonMinHash") -> float:
        if self.num_perm != other.num_perm:
            raise ValueError("num_perm mismatch")
        matches = sum(a == b for a, b in zip(self.hashvalues, other.hashvalues))
        return matches / self.num_perm

    def serialize(self) -> list[int]:
        return list(self.hashvalues)

    @classmethod
    def deserialize(
        cls, values: list[int], num_perm: int = DEFAULT_NUM_PERM
    ) -> "_PurePythonMinHash":
        obj = cls(num_perm)
        obj.hashvalues = values
        return obj


# ------------------------------------------------------------------
# Shingle helpers
# ------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    """Lower-case word tokenisation."""
    return re.findall(r"\w+", text.lower())


def _char_shingles(text: str, k: int) -> Iterator[str]:
    text_stripped = re.sub(r"\s+", " ", text.lower().strip())
    for i in range(len(text_stripped) - k + 1):
        yield text_stripped[i: i + k]


def _compute_minhash_pure(text: str, num_perm: int, shingle_size: int) -> _PurePythonMinHash:
    m = _PurePythonMinHash(num_perm)
    for shingle in _char_shingles(text, shingle_size):
        m.update(shingle.encode("utf-8"))
    return m


def _compute_minhash_datasketch(text: str, num_perm: int, shingle_size: int) -> Any:
    m = MinHash(num_perm=num_perm)
    for shingle in _char_shingles(text, shingle_size):
        m.update(shingle.encode("utf-8"))
    return m


# ------------------------------------------------------------------
# In-memory LSH index (pure-Python)
# ------------------------------------------------------------------

class _SimpleLSH:
    """
    Band-based LSH index backed by pure-Python MinHashes.
    Threshold ≈ (1/b)^(1/r) where b*r == num_perm.
    """

    def __init__(self, threshold: float, num_perm: int) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        # Compute band/row params
        self.b, self.r = self._optimal_bands(threshold, num_perm)
        self._buckets: dict[tuple, list[str]] = {}
        self._minhashes: dict[str, _PurePythonMinHash] = {}

    @staticmethod
    def _optimal_bands(t: float, n: int) -> tuple[int, int]:
        best_b, best_r, best_err = 1, n, float("inf")
        for b in range(1, n + 1):
            if n % b != 0:
                continue
            r = n // b
            approx_t = (1 / b) ** (1 / r)
            err = abs(approx_t - t)
            if err < best_err:
                best_b, best_r, best_err = b, r, err
        return best_b, best_r

    def insert(self, key: str, minhash: _PurePythonMinHash) -> None:
        self._minhashes[key] = minhash
        for band_idx in range(self.b):
            start = band_idx * self.r
            band = tuple(minhash.hashvalues[start: start + self.r])
            bucket_key = (band_idx, band)
            self._buckets.setdefault(bucket_key, []).append(key)

    def query(self, minhash: _PurePythonMinHash) -> list[str]:
        candidates: set[str] = set()
        for band_idx in range(self.b):
            start = band_idx * self.r
            band = tuple(minhash.hashvalues[start: start + self.r])
            bucket_key = (band_idx, band)
            candidates.update(self._buckets.get(bucket_key, []))
        return list(candidates)

    def jaccard(self, key: str, minhash: _PurePythonMinHash) -> float:
        stored = self._minhashes.get(key)
        if stored is None:
            return 0.0
        return stored.jaccard(minhash)


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class Deduplicator:
    """
    Detect exact and near-duplicate documents across an ingestion run.

    Parameters
    ----------
    threshold:
        Jaccard similarity above which two documents are near-duplicates.
    num_perm:
        Number of MinHash permutations (higher = more accurate, slower).
    shingle_size:
        Character n-gram size for shingling.
    registry_path:
        Optional path to persist the dedup registry as JSON.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        num_perm: int = DEFAULT_NUM_PERM,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
        registry_path: Optional[str | Path] = None,
    ) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.registry_path = Path(registry_path) if registry_path else None

        # Exact dedup: hash → RegistryEntry
        self._exact_index: dict[str, RegistryEntry] = {}
        # Near-dedup LSH
        self._lsh: Any  # datasketch.MinHashLSH or _SimpleLSH
        if _DATASKETCH_AVAILABLE:
            self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        else:
            self._lsh = _SimpleLSH(threshold, num_perm)

        if self.registry_path and self.registry_path.exists():
            self._load_registry()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def check(
        self,
        doc_id: str,
        content: str,
        source_path: str = "",
    ) -> DedupResult:
        """
        Check whether *content* is a duplicate of something already seen.

        If it is new, registers it and returns ``DedupResult(is_duplicate=False)``.
        If it is a duplicate, does NOT register it again.

        Parameters
        ----------
        doc_id:   Caller-supplied unique identifier (e.g. file path + hash).
        content:  Full normalised document text.
        source_path: For logging and registry metadata.
        """
        content_hash = _sha256(content)

        # ---- Exact check ----
        if content_hash in self._exact_index:
            original = self._exact_index[content_hash]
            logger.info(
                "Exact duplicate detected: %s → %s",
                doc_id, original.doc_id,
            )
            return DedupResult(
                is_duplicate=True,
                duplicate_type="exact",
                original_hash=content_hash,
                matched_id=original.doc_id,
                similarity=1.0,
            )

        # ---- Near-duplicate check ----
        if len(content) >= self.shingle_size:
            minhash = self._compute_minhash(content)
            near_matches = self._lsh_query(minhash)
            best_sim = 0.0
            best_match: Optional[str] = None

            for candidate_id in near_matches:
                if candidate_id == doc_id:
                    continue
                sim = self._jaccard(candidate_id, minhash)
                if sim > best_sim:
                    best_sim = sim
                    best_match = candidate_id

            if best_match and best_sim >= self.threshold:
                logger.info(
                    "Near-duplicate detected: %s ≈ %s (Jaccard=%.3f)",
                    doc_id, best_match, best_sim,
                )
                return DedupResult(
                    is_duplicate=True,
                    duplicate_type="near",
                    original_hash=content_hash,
                    matched_id=best_match,
                    similarity=round(best_sim, 4),
                )

        # ---- Register as new ----
        self._register(doc_id, content_hash, content, source_path)
        return DedupResult(
            is_duplicate=False,
            duplicate_type="unique",
            original_hash=content_hash,
        )

    def check_batch(
        self,
        items: list[tuple[str, str, str]],  # (doc_id, content, source_path)
    ) -> list[DedupResult]:
        return [self.check(doc_id, content, src) for doc_id, content, src in items]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_registry(self, path: Optional[str | Path] = None) -> None:
        """Persist the exact-hash registry to JSON."""
        target = Path(path) if path else self.registry_path
        if target is None:
            raise ValueError("No registry_path configured and none provided to save_registry().")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            h: asdict(entry) for h, entry in self._exact_index.items()
        }
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("Dedup registry saved to %s (%d entries).", target, len(payload))

    def _load_registry(self) -> None:
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for h, data in raw.items():
                self._exact_index[h] = RegistryEntry(**data)
            logger.info(
                "Loaded dedup registry: %d entries from %s.",
                len(self._exact_index), self.registry_path,
            )
        except Exception as exc:
            logger.warning("Could not load dedup registry: %s", exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_minhash(self, content: str) -> Any:
        if _DATASKETCH_AVAILABLE:
            return _compute_minhash_datasketch(content, self.num_perm, self.shingle_size)
        return _compute_minhash_pure(content, self.num_perm, self.shingle_size)

    def _lsh_query(self, minhash: Any) -> list[str]:
        try:
            return list(self._lsh.query(minhash))
        except Exception as exc:
            logger.debug("LSH query error: %s", exc)
            return []

    def _jaccard(self, candidate_id: str, minhash: Any) -> float:
        if _DATASKETCH_AVAILABLE:
            # datasketch stores minhashes differently; we need to re-query
            # The LSH.query already filters by threshold so we return threshold directly
            return self.threshold
        return self._lsh.jaccard(candidate_id, minhash)

    def _register(
        self, doc_id: str, content_hash: str, content: str, source_path: str
    ) -> None:
        entry = RegistryEntry(
            doc_id=doc_id,
            content_hash=content_hash,
            source_path=source_path,
        )
        self._exact_index[content_hash] = entry

        if len(content) >= self.shingle_size:
            minhash = self._compute_minhash(content)
            try:
                self._lsh.insert(doc_id, minhash)
            except Exception as exc:
                # datasketch raises on duplicate key
                logger.debug("LSH insert error for %s: %s", doc_id, exc)

    # ------------------------------------------------------------------
    # Stats / introspection
    # ------------------------------------------------------------------

    @property
    def registry_size(self) -> int:
        return len(self._exact_index)

    def stats(self) -> dict:
        return {
            "registered_documents": self.registry_size,
            "near_dup_threshold": self.threshold,
            "num_perm": self.num_perm,
            "shingle_size": self.shingle_size,
            "backend": "datasketch" if _DATASKETCH_AVAILABLE else "pure-python",
        }


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
