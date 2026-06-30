# Architecture Overview

## System Design

ORION RAG Studio is a 12-phase production-grade RAG pipeline with a modular, layered design.

```
                         ┌────────────────────────────────────────────┐
                         │              ORION Frontend UI              │
                         │           (Next.js + TypeScript)           │
                         └───────────────────┬────────────────────────┘
                                             │ REST API
                         ┌───────────────────▼────────────────────────┐
                         │         FastAPI API Layer (api/)            │
                         │   auth • routes • middleware • deps         │
                         └──────────┬─────────────────┬───────────────┘
                                    │                 │
               ┌────────────────────▼──┐   ┌──────────▼─────────────────┐
               │  Core Orchestrator     │   │   Ingestion Pipeline        │
               │  (core/orchestrator)   │   │   PDF/DOCX/HTML/MD/Email   │
               └──────────┬────────────┘   └──────────┬─────────────────┘
                          │                            │
        ┌─────────────────┼────────────────┐           │
        │                 │                │           ▼
┌───────▼──────┐  ┌───────▼──────┐  ┌─────▼───┐  ┌──────────────────────┐
│   Retrieval  │  │  Confidence  │  │  Memory │  │   Indexing Layer      │
│  BM25+Vector │  │  Scoring     │  │ Session │  │  Chunking+Embeddings  │
│  RRF Fusion  │  │  Hallucin.   │  │ +Postgres│  │  Qdrant/Weaviate     │
└───────┬──────┘  └───────┬──────┘  └─────────┘  └──────────────────────┘
        │                 │
┌───────▼──────┐  ┌───────▼──────┐
│  Reranking   │  │  Generation  │
│  BGE/Cohere  │  │  GPT4/Claude │
└───────┬──────┘  └───────┬──────┘
        │                 │
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐
        │ Citation Engine  │
        │ Claim→Page Map   │
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐     ┌─────────────────┐
        │ Caching (Redis)  │     │ Observability    │
        │ Embed+Retrieval  │     │ Langfuse+Phoenix │
        │ +Response Cache  │     │ Prometheus/Otel  │
        └──────────────────┘     └─────────────────┘
```

## Data Flow

1. **Document Ingestion** → Raw files parsed to `UnifiedDocument`
2. **Semantic Chunking** → Documents split into `Chunk` objects with metadata
3. **Embedding Generation** → Chunks vectorized by BGE/E5/OpenAI models
4. **Vector Indexing** → Vectors stored in Qdrant collections
5. **User Query** → BM25 sparse + Dense vector retrieval run in parallel
6. **Hybrid Fusion** → BM25 and vector scores merged via RRF
7. **Reranking** → Cross-encoder rescore to Top-10
8. **Confidence Scoring** → Weighted aggregate of evidence signals
9. **Generation** → LLM produces grounded answer from constrained prompt
10. **Citation Mapping** → Claims traced back to source pages
11. **Cache + Memory** → Results cached, session context updated
12. **Telemetry** → Full trace recorded in Langfuse/OpenTelemetry

## Key Design Principles

- **Schema-first**: All inter-module contracts defined as Pydantic models
- **Async-native**: FastAPI + asyncio throughout for maximum throughput
- **Provider-agnostic**: Factory pattern for LLMs, embeddings, and vector stores
- **Observable by default**: Every pipeline step is traced and metered
