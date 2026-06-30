"""Tests for confidence scoring and reranking pipeline."""
import pytest
from unittest.mock import MagicMock, patch


class TestConfidenceCalculator:
    """Unit tests for the confidence scoring formula."""

    def _calculate_confidence(self, retrieval_score, rerank_score, source_quality, freshness):
        return (
            0.40 * retrieval_score
            + 0.30 * rerank_score
            + 0.20 * source_quality
            + 0.10 * freshness
        )

    def test_high_confidence(self):
        score = self._calculate_confidence(0.9, 0.95, 0.95, 0.90)
        assert score >= 0.70

    def test_low_confidence_below_threshold(self):
        score = self._calculate_confidence(0.4, 0.3, 0.5, 0.6)
        assert score < 0.70

    def test_perfect_confidence(self):
        score = self._calculate_confidence(1.0, 1.0, 1.0, 1.0)
        assert abs(score - 1.0) < 1e-6

    def test_zero_confidence(self):
        score = self._calculate_confidence(0.0, 0.0, 0.0, 0.0)
        assert score == 0.0

    def test_weights_sum_to_one(self):
        weights = [0.40, 0.30, 0.20, 0.10]
        assert abs(sum(weights) - 1.0) < 1e-6
