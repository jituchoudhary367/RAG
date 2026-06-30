"""
ndcg.py
-------
Normalised Discounted Cumulative Gain (NDCG@K).

Supports binary (0/1) and graded (integer) relevance labels.

    DCG@K  = Σ_{i=1}^{K}  rel_i / log2(i + 1)
    NDCG@K = DCG@K / IDCG@K

where IDCG@K is the DCG of the ideal (perfectly ranked) list.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

RelevanceMap = Dict[str, int]  # doc_id → relevance grade (0 = irrelevant)


class NDCG:
    """
    Compute NDCG@K for single queries or batches.

    Parameters
    ----------
    k:
        Cut-off rank.
    gain_scheme:
        ``"binary"``  – rel ∈ {0, 1}
        ``"exponential"`` – 2^rel - 1  (standard for graded relevance)
    """

    def __init__(self, k: int = 5, gain_scheme: str = "binary") -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        if gain_scheme not in ("binary", "exponential"):
            raise ValueError("gain_scheme must be 'binary' or 'exponential'.")
        self.k = k
        self.gain_scheme = gain_scheme

    # ------------------------------------------------------------------

    def score(
        self,
        retrieved: Sequence[str],
        relevance_map: RelevanceMap,
    ) -> float:
        """
        Compute NDCG@K for a single query.

        Parameters
        ----------
        retrieved:
            Ordered retrieved IDs.
        relevance_map:
            Mapping from doc_id to integer relevance grade.
            IDs not present are treated as grade 0.

        Returns
        -------
        float in [0, 1].
        """
        if not relevance_map:
            logger.debug("NDCG: empty relevance map; returning 0.0.")
            return 0.0

        top_k = list(retrieved[: self.k])
        rel_grades = [relevance_map.get(doc_id, 0) for doc_id in top_k]
        dcg = self._dcg(rel_grades)

        ideal_grades = sorted(relevance_map.values(), reverse=True)[: self.k]
        idcg = self._dcg(ideal_grades)

        if idcg == 0.0:
            return 0.0
        return dcg / idcg

    def score_from_sets(
        self,
        retrieved: Sequence[str],
        relevant: Sequence[str],
    ) -> float:
        """
        Binary-relevance convenience wrapper.

        Parameters
        ----------
        retrieved:
            Ordered retrieved IDs.
        relevant:
            Ground-truth relevant IDs (all grade = 1).
        """
        relevance_map = {doc_id: 1 for doc_id in relevant}
        return self.score(retrieved, relevance_map)

    def score_batch(
        self,
        retrieved_list: List[Sequence[str]],
        relevance_maps: List[RelevanceMap],
    ) -> np.ndarray:
        """
        Compute NDCG@K for a batch using graded relevance maps.

        Returns
        -------
        np.ndarray of shape (n_queries,)
        """
        if len(retrieved_list) != len(relevance_maps):
            raise ValueError("Lists must have the same length.")

        scores = np.array(
            [self.score(r, rm) for r, rm in zip(retrieved_list, relevance_maps)],
            dtype=np.float64,
        )
        logger.debug(
            "NDCG@%d batch: mean=%.4f  std=%.4f  n=%d",
            self.k, scores.mean(), scores.std(), len(scores),
        )
        return scores

    def score_batch_from_sets(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> np.ndarray:
        """Batch NDCG with binary relevance sets."""
        maps = [{doc_id: 1 for doc_id in rel} for rel in relevant_list]
        return self.score_batch(retrieved_list, maps)

    def mean_score(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> float:
        return float(self.score_batch_from_sets(retrieved_list, relevant_list).mean())

    # ------------------------------------------------------------------

    def _gain(self, rel: int) -> float:
        if self.gain_scheme == "exponential":
            return 2**rel - 1
        return float(rel > 0)

    def _dcg(self, grades: List[int]) -> float:
        return sum(
            self._gain(rel) / math.log2(i + 2)
            for i, rel in enumerate(grades)
        )
