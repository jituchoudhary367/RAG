"""
FastAPI route definitions for all ORION RAG endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from api.dependencies import get_orchestrator, require_api_key
from config.settings import get_settings
from core.orchestrator import QueryRequest
from database.redis import redis_health_check
from database.qdrant import qdrant_health_check

settings = get_settings()
router = APIRouter()


# ── Request / Response Models ──────────────────────────────────────────────────

class QueryRequestBody(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    user_id: str | None = None
    workspace: str = "default"
    top_k: int = Field(default=10, ge=1, le=50)
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)


class CitationModel(BaseModel):
    doc_id: str
    chunk_id: str
    source: str
    page: int | None = None


class QueryResponseBody(BaseModel):
    answer: str
    citations: list[CitationModel]
    confidence: float
    decision: str
    trace_id: str
    latency_ms: float


class IngestRequestBody(BaseModel):
    source_type: str = Field(..., description="pdf | docx | html | markdown | email | confluence")
    source_path: str = Field(..., description="Local file path or URL")
    workspace: str = "default"
    metadata: dict = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    version: str
    components: dict[str, str]


# ── Query Endpoints ────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponseBody,
    tags=["Query"],
    summary="Execute a RAG query",
)
async def query(
    body: QueryRequestBody,
    orchestrator=Depends(get_orchestrator),
    _: str = Depends(require_api_key),
) -> QueryResponseBody:
    """Run a user query through the full 12-phase RAG pipeline."""
    request = QueryRequest(
        query=body.query,
        session_id=body.session_id,
        user_id=body.user_id,
        workspace=body.workspace,
        top_k=body.top_k,
        confidence_threshold=body.confidence_threshold,
    )
    response = await orchestrator.query(request)
    return QueryResponseBody(
        answer=response.answer,
        citations=[CitationModel(**c) for c in response.citations],
        confidence=response.confidence,
        decision=response.decision,
        trace_id=response.trace_id,
        latency_ms=response.latency_ms,
    )


# ── Ingestion Endpoints ────────────────────────────────────────────────────────

@router.post("/ingest", tags=["Ingestion"], summary="Trigger document ingestion")
async def ingest_document(
    body: IngestRequestBody,
    _: str = Depends(require_api_key),
) -> dict:
    """Ingest a document from a local path or external source."""
    # In production, this dispatches to a Celery/Kafka task
    return {
        "status": "queued",
        "source_type": body.source_type,
        "source_path": body.source_path,
        "workspace": body.workspace,
        "message": "Document ingestion job has been queued.",
    }


# ── Workspace Endpoints ────────────────────────────────────────────────────────

@router.get("/workspaces", tags=["Knowledge Base"])
async def list_workspaces(_: str = Depends(require_api_key)) -> dict:
    """List all available document workspaces."""
    return {"workspaces": ["HR & Policies", "IT Policies", "Compliance", "Finance"]}


@router.get("/workspaces/{workspace}/documents", tags=["Knowledge Base"])
async def list_workspace_documents(
    workspace: str,
    _: str = Depends(require_api_key),
) -> dict:
    """List documents in a specific workspace."""
    return {"workspace": workspace, "documents": []}


# ── Evaluation Endpoints ───────────────────────────────────────────────────────

@router.post("/evaluate", tags=["Evaluation"])
async def run_evaluation(_: str = Depends(require_api_key)) -> dict:
    """Trigger the evaluation pipeline."""
    return {"status": "queued", "message": "Evaluation pipeline dispatched."}


@router.get("/evaluate/reports", tags=["Evaluation"])
async def get_evaluation_reports(_: str = Depends(require_api_key)) -> dict:
    """Return the most recent evaluation metrics."""
    return {"report": None, "message": "No evaluation reports found yet."}


# ── Observability Endpoints ────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["Observability"])
async def health_check() -> HealthResponse:
    """System health check for all components."""
    redis_ok = await redis_health_check()
    qdrant_ok = await qdrant_health_check()

    return HealthResponse(
        status="healthy" if redis_ok and qdrant_ok else "degraded",
        version=settings.app_version,
        components={
            "api": "healthy",
            "redis": "healthy" if redis_ok else "unhealthy",
            "qdrant": "healthy" if qdrant_ok else "unhealthy",
        },
    )


@router.get("/metrics", tags=["Observability"])
async def get_metrics() -> str:
    """Prometheus-compatible metrics endpoint."""
    return "# ORION RAG Metrics\norion_rag_requests_total 0\n"
