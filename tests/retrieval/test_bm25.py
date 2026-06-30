"""Tests for BM25 retriever."""
import pytest
from rank_bm25 import BM25Okapi


class TestBM25Retriever:
    def setup_method(self):
        corpus = [
            "employees are entitled to 20 days paid leave annually",
            "remote work is allowed up to three days per week",
            "all security policies must be followed by remote workers",
        ]
        tokenized = [doc.lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus = corpus

    def test_query_returns_scores(self):
        query = "remote work policy"
        scores = self.bm25.get_scores(query.lower().split())
        assert len(scores) == len(self.corpus)
        assert all(s >= 0 for s in scores)

    def test_top_result_is_relevant(self):
        query = "remote work days per week"
        scores = self.bm25.get_scores(query.lower().split())
        top_idx = scores.argmax()
        assert "remote" in self.corpus[top_idx]

    def test_exact_phrase_scores_highest(self):
        query = "paid leave annually"
        scores = self.bm25.get_scores(query.lower().split())
        top_idx = scores.argmax()
        assert "paid leave" in self.corpus[top_idx]

    def test_empty_query_returns_zeros(self):
        scores = self.bm25.get_scores([])
        assert all(s == 0 for s in scores)
