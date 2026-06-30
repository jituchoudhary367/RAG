# API Reference

Base URL: `http://localhost:8000`

## Authentication

All endpoints require an API key in the header:
```
X-API-Key: your-api-key
```

---

## Query Endpoints

### POST /api/v1/query
Execute a RAG query against the knowledge base.

**Request Body:**
```json
{
  "query": "What is the company remote work policy?",
  "top_k": 10,
  "confidence_threshold": 0.70,
  "session_id": "sess_001",
  "user_id": "user_123",
  "workspace": "HR & Policies"
}
```

**Response:**
```json
{
  "answer": "Employees may work remotely up to 3 days per week...",
  "citations": [
    { "doc_id": "123", "chunk_id": "chunk_001", "source": "HR Policy.pdf", "page": 17 }
  ],
  "confidence": 0.91,
  "retrieval_results": [...],
  "trace_id": "trace_abc123"
}
```

### GET /api/v1/query/{query_id}
Retrieve a previously executed query result from cache.

---

## Ingestion Endpoints

### POST /api/v1/ingest
Trigger document ingestion for a file or URL.

**Request Body:**
```json
{
  "source_type": "pdf",
  "source_path": "/documents/policy.pdf",
  "workspace": "HR & Policies",
  "metadata": { "author": "HR", "version": "v3" }
}
```

### GET /api/v1/ingest/status/{job_id}
Poll ingestion job status.

---

## Knowledge Base Endpoints

### GET /api/v1/workspaces
List all workspaces (document libraries).

### GET /api/v1/workspaces/{workspace}/documents
List all documents in a workspace.

### DELETE /api/v1/workspaces/{workspace}/documents/{doc_id}
Remove a document from the knowledge base.

---

## Evaluation Endpoints

### POST /api/v1/evaluate
Run the evaluation pipeline against a test dataset.

### GET /api/v1/evaluate/reports
Retrieve the latest evaluation metrics report.

---

## Observability Endpoints

### GET /api/v1/health
System health check.

### GET /api/v1/metrics
Prometheus-formatted metrics endpoint.

### GET /api/v1/traces
Recent pipeline traces (last 100).
