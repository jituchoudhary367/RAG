"""
mrr.py
------
Mean Reciprocal Rank (MRR).

For each query the reciprocal rank is:

    RR = 1 / rank_of_first_relevant_result

If no relevant document appears in the retrieved list, RR = 0.
MRR is the mean of RR values across all queries.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class MeanReciprocalRank:
    """
    Compute MRR for single queries or batches.

    Parameters
    ----------
    max_rank:
        Only consider retrieved results up to this rank.
        ``None`` evaluates the full list.
    """

    def __init__(self, max_rank: Optional[int] = None) -> None:
        if max_rank is not None and max_rank < 1:
            raise ValueError("max_rank must be >= 1.")
        self.max_rank = max_rank

    # ------------------------------------------------------------------

    def reciprocal_rank(
        self,
        retrieved: Sequence[str],
        relevant: Sequence[str],
    ) -> float:
        """
        Compute the Reciprocal Rank for a single query.

        Parameters
        ----------
        retrieved:
            Ordered list of retrieved IDs (index 0 = rank 1).
        relevant:
            Set of ground-truth relevant IDs.

        Returns
        -------
        float
            1/rank of first hit, or 0.0 if no hit found.
        """
        relevant_set = set(relevant)
        if not relevant_set:
            logger.debug("MRR: empty relevant set; returning 0.0.")
            return 0.0

        cutoff = retrieved if self.max_rank is None else retrieved[: self.max_rank]
        for rank, doc_id in enumerate(cutoff, start=1):
            if doc_id in relevant_set:
                return 1.0 / rank
        return 0.0

    def score_batch(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> np.ndarray:
        """
        Compute RR for each query in a batch.

        Returns
        -------
        np.ndarray of shape (n_queries,)
        """
        if len(retrieved_list) != len(relevant_list):
            raise ValueError("Lists must have the same length.")

        scores = np.array(
            [self.reciprocal_rank(r, rel) for r, rel in zip(retrieved_list, relevant_list)],
            dtype=np.float64,
        )
        logger.debug(
            "MRR batch: mean=%.4f  std=%.4f  n=%d",
            scores.mean(), scores.std(), len(scores),
        )
        return scores

    def mean_reciprocal_rank(
        self,
        retrieved_list: List[Sequence[str]],
        relevant_list: List[Sequence[str]],
    ) -> float:
        """Return the overall MRR across a batch."""
        return float(self.score_batch(retrieved_list, relevant_list).mean())
