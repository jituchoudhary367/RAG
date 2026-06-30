"""Integration tests for the full RAG orchestrator pipeline."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from core.orchestrator import RAGOrchestrator, QueryRequest
from core.exceptions import QueryTooLongError


class TestRAGOrchestrator:
    def setup_method(self):
        self.mock_retriever = AsyncMock()
        self.mock_retriever.retrieve.return_value = [
            {
                "chunk_id": "chunk_001",
                "doc_id": "doc_123",
                "chunk_text": "Employees may work remotely up to 3 days per week.",
                "bm25_score": 0.82,
                "vector_score": 0.91,
                "final_score": 0.865,
                "source": "HR_Policy.pdf",
            }
        ]

        self.mock_reranker = AsyncMock()
        self.mock_reranker.rerank.return_value = self.mock_retriever.retrieve.return_value

        self.mock_confidence = AsyncMock()
        self.mock_confidence.score.return_value = {"confidence": 0.92, "decision": "answer"}

        self.mock_generator = AsyncMock()
        self.mock_generator.generate.return_value = {
            "answer": "Employees may work remotely up to 3 days per week with manager approval."
        }

        self.mock_citation = AsyncMock()
        self.mock_citation.map_citations.return_value = [
            {"doc_id": "doc_123", "chunk_id": "chunk_001", "source": "HR_Policy.pdf", "page": 17}
        ]

        self.orchestrator = RAGOrchestrator(
            retriever=self.mock_retriever,
            reranker=self.mock_reranker,
            confidence_engine=self.mock_confidence,
            generator=self.mock_generator,
            citation_engine=self.mock_citation,
        )

    @pytest.mark.asyncio
    async def test_query_returns_answer(self):
        request = QueryRequest(query="What is the remote work policy?")
        response = await self.orchestrator.query(request)
        assert "3 days" in response.answer
        assert response.decision == "answer"
        assert response.confidence == 0.92

    @pytest.mark.asyncio
    async def test_query_too_long_raises(self):
        request = QueryRequest(query="x" * 2001)
        with pytest.raises(QueryTooLongError):
            await self.orchestrator.query(request)

    @pytest.mark.asyncio
    async def test_low_confidence_returns_refusal(self):
        self.mock_confidence.score.return_value = {"confidence": 0.30, "decision": "refuse"}
        request = QueryRequest(query="What is the leave policy?", confidence_threshold=0.70)
        response = await self.orchestrator.query(request)
        assert response.decision == "refuse"
        assert "couldn't find" in response.answer.lower()

    @pytest.mark.asyncio
    async def test_citations_returned(self):
        request = QueryRequest(query="Remote work days?")
        response = await self.orchestrator.query(request)
        assert len(response.citations) == 1
        assert response.citations[0]["source"] == "HR_Policy.pdf"

    @pytest.mark.asyncio
    async def test_trace_id_is_unique(self):
        req1 = QueryRequest(query="Query 1")
        req2 = QueryRequest(query="Query 2")
        r1 = await self.orchestrator.query(req1)
        r2 = await self.orchestrator.query(req2)
        assert r1.trace_id != r2.trace_id
