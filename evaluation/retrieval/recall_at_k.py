"""
recall_at_k.py
--------------
Recall@K: fraction of relevant documents that appear in the top-K
retrieved results.

    Recall@K = |Relevant ∩ Retrieved@K| / |Relevant|

If the relevant set is empty the score is defined as 0.0 (conservative)
or 1.0 (optimistic); this implementation uses 0.0.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class RecallAtK:
    """
    Compute Recall@K for single queries or batches.

    Parameters
    ----------
    k:
        Cut-off rank.  Only the first *k* retrieved IDs are evaluated.
    """

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k = k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        retrieved: Sequence[str],
        relevant: Sequence[str],
    ) -> float:
        """
        Compute Recall@K for a single query.

        Parameters
        ----------
        retrieved:
            Ordered list of retrieved chunk / document IDs (first = highest rank).
        relevant:
            Set of ground-truth relevant IDs.

        Returns
        -------
        float
            Recall@K in [0, 1].
        """
        relevant_set = set(relevant)
        if not relevant_set:
            logger.debug("Recall@K: empty relevant set; returning 0.0.")
            return 0.0

        top_k = set(retrieved[: self.k])
        hits = len(top_k & relevant_set)
        return hits / len(relevant_set)

    def score_batch(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> np.ndarray:
        """
        Compute Recall@K for a batch of queries.

        Parameters
        ----------
        retrieved_list:
            One ordered retrieved list per query.
        relevant_list:
            One relevant-ID list per query.

        Returns
        -------
        np.ndarray of shape (n_queries,)
            Per-query Recall@K scores.
        """
        if len(retrieved_list) != len(relevant_list):
            raise ValueError("retrieved_list and relevant_list must have the same length.")

        scores = np.array(
            [self.score(r, rel) for r, rel in zip(retrieved_list, relevant_list)],
            dtype=np.float64,
        )
        logger.debug(
            "Recall@%d batch: mean=%.4f  std=%.4f  n=%d",
            self.k, scores.mean(), scores.std(), len(scores),
        )
        return scores

    def mean_score(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> float:
        """Return the mean Recall@K over a batch."""
        return float(self.score_batch(retrieved_list, relevant_list).mean())
