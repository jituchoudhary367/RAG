# Enterprise Retrieval-Augmented Generation (RAG) Pipeline

A comprehensive, production-ready, 12-phase Retrieval-Augmented Generation (RAG) architecture. This modular pipeline scales from basic document ingestion to a distributed, highly observable, and evaluated enterprise knowledge engine.

---

## 🏗 Architecture Overview (12 Phases)

This project is meticulously organized into 12 distinct phases, each handling a critical component of a robust RAG system:

1.  **Ingestion (`ingestion/`)**: Parsers and cleaners for raw files (PDFs, Word, HTML, Confluence, etc.) to a unified metadata-rich format.
2.  **Indexing (`indexing/`)**: Semantic chunking using LlamaIndex/Semantic-Chunker, embedding generation (BGE, e5, OpenAI), and vector database ingestion (Qdrant, Weaviate, Milvus, Pinecone).
3.  **Retrieval (`retrieval/`)**: Hybrid search combining Sparse (BM25) and Dense (Vectors) retrieval using Reciprocal Rank Fusion (RRF).
4.  **Reranking (`reranking/`)**: Cross-encoder relevance scoring (BGE-Reranker, Cohere, Voyage) to filter the top-K most relevant chunks.
5.  **Confidence Scoring (`confidence/`)**: Custom evaluation engine to measure source quality, retrieval score, and freshness to autonomously decide whether to answer or refuse a query (hallucination prevention).
6.  **Constrained Generation (`generation/`)**: Grounded generation using LLMs (GPT-4, Claude, Gemini) with strictly enforced Pydantic output schemas and prompt guardrails.
7.  **Citation Engine (`citations/`)**: Claim detection and page-level source mapping to enforce verifiable inline citations `[Document p.X]`.
8.  **Caching Layer (`caching/`)**: Redis-backed cache layer for embeddings, retrieval queries, and LLM responses to optimize latency and costs.
9.  **Memory Layer (`memory/`)**: Session persistence (Redis) and long-term user profile tracking (PostgreSQL) using LangGraph for context-aware interactions.
10. **Evaluation Framework (`evaluation/`)**: Automated quality measurement (Recall@K, MRR, Faithfulness, Context Precision) using Ragas, DeepEval, and TruLens.
11. **Observability (`observability/`)**: Tracing, telemetry, and monitoring using Langfuse, Phoenix, LangSmith, and OpenTelemetry to track latency, tokens, cost, and hallucination rates.
12. **Scalability (`scalability/`)**: Distributed horizontal scaling architectures using Kafka, Celery/Ray, FastAPI load balancing, and Kubernetes/Helm charts for high availability.

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.12+
*   `uv` (Extremely fast Python package installer and resolver)

### 1. Environment Setup

Clone the repository and set up your virtual environment using `uv`:

```bash
# Create a virtual environment
uv venv

# Activate the virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install all dependencies
uv pip install -r requirements.txt
```

### 2. Configuration

Configure your environment variables by editing the `.env` file in the root directory. Fill out the necessary API keys for the modules you intend to use.

*   **LLMs:** `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`
*   **Vector DBs:** `QDRANT_URL`, `WEAVIATE_URL`, `PINECONE_API_KEY`, etc.
*   **Tracing:** `LANGFUSE_PUBLIC_KEY`, `LANGCHAIN_API_KEY`

---

## 📁 Repository Structure

```
RAG/
├── caching/            # Redis integration, TTL management, Cache schemas
├── citations/          # Claim extraction, page mapping, inline formatting
├── confidence/         # Hallucination prevention, source quality validation
├── evaluation/         # Ragas/DeepEval pipelines, Recall/MRR metrics
├── generation/         # LLM Prompts, Pydantic parsers, Generation pipeline
├── indexing/           # Chunking (Semantic/Section), Embeddings, Vector Stores
├── ingestion/          # Document loaders (PDF, HTML, DOCX) and text cleaners
├── memory/             # Redis Session memory, Postgres user profiles
├── observability/      # Langfuse tracing, Latency/Cost monitoring
├── reranking/          # Cross-encoders (BGE, Cohere), Top-K selectors
├── retrieval/          # Hybrid search (BM25 + Vectors), RRF Fusion
├── scalability/        # Kafka, Celery, FastAPI, Kubernetes (Docker/Helm)
├── .env                # Environment variables
├── requirements.txt    # Project dependencies
└── README.md           # You are here
```

---

## 🛠 Active Development Notes
This pipeline provides the foundational interfaces and structural scaffolding for scaling RAG applications. Implementations in specific scripts can be swapped or upgraded without affecting adjacent layers thanks to modular schemas.
