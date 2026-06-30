"""
scoring/score_normalizer.py

Utilities for normalising raw reranker scores into the [0, 1] range.
"""

from __future__ import annotations

import logging
import math
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class NormalisationStrategy(str, Enum):
    """Available score normalisation strategies."""

    MIN_MAX = "min_max"
    SIGMOID = "sigmoid"
    SOFTMAX = "softmax"


def min_max_normalise(scores: list[float]) -> list[float]:
    """
    Linearly rescale scores to [0, 1].

    Handles the degenerate case where all scores are identical by returning
    uniform 1.0 values (all chunks equally relevant).
    """
    if not scores:
        return []

    arr = np.array(scores, dtype=float)
    lo, hi = arr.min(), arr.max()

    if math.isclose(lo, hi, rel_tol=1e-9):
        logger.debug("All rerank scores identical (%.4f); returning uniform weights", lo)
        return [1.0] * len(scores)

    normalised = (arr - lo) / (hi - lo)
    return normalised.tolist()


def sigmoid_normalise(scores: list[float]) -> list[float]:
    """
    Apply element-wise sigmoid to map arbitrary logits to (0, 1).

    Useful when the reranker returns unbounded logit scores.
    """
    if not scores:
        return []

    arr = np.array(scores, dtype=float)
    # Clamp to avoid overflow in exp for extreme values
    arr = np.clip(arr, -500, 500)
    return (1.0 / (1.0 + np.exp(-arr))).tolist()


def softmax_normalise(scores: list[float]) -> list[float]:
    """
    Apply softmax so that scores form a probability distribution over chunks.

    Uses the numerically stable max-subtraction trick.
    """
    if not scores:
        return []

    arr = np.array(scores, dtype=float)
    shifted = arr - arr.max()
    exp_scores = np.exp(shifted)
    return (exp_scores / exp_scores.sum()).tolist()


def normalise_scores(
    scores: list[float],
    strategy: NormalisationStrategy = NormalisationStrategy.MIN_MAX,
) -> list[float]:
    """
    Dispatch to the requested normalisation strategy.

    Args:
        scores:   Raw scores from the reranker.
        strategy: Normalisation method to apply.

    Returns:
        Scores in [0, 1] (or (0, 1) for sigmoid/softmax).

    Raises:
        ValueError: If an unknown strategy is supplied.
    """
    if not scores:
        return []

    dispatch = {
        NormalisationStrategy.MIN_MAX: min_max_normalise,
        NormalisationStrategy.SIGMOID: sigmoid_normalise,
        NormalisationStrategy.SOFTMAX: softmax_normalise,
    }

    fn = dispatch.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown normalisation strategy: {strategy!r}")

    normalised = fn(scores)
    logger.debug(
        "Normalised %d scores via %s | min=%.4f max=%.4f",
        len(scores),
        strategy,
        min(normalised),
        max(normalised),
    )
    return normalised
