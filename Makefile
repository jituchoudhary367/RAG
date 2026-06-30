.PHONY: help install dev test lint format run ingest index evaluate migrate docker-up docker-down clean

help:
	@echo "ORION RAG Studio — Available Commands"
	@echo "======================================"
	@echo "  make install       Install all dependencies"
	@echo "  make dev           Run FastAPI dev server"
	@echo "  make test          Run all tests"
	@echo "  make lint          Run ruff linter"
	@echo "  make format        Format code with ruff"
	@echo "  make ingest        Run document ingestion"
	@echo "  make index         Build vector index"
	@echo "  make evaluate      Run evaluation pipeline"
	@echo "  make migrate       Run database migrations"
	@echo "  make docker-up     Start all Docker services"
	@echo "  make docker-down   Stop all Docker services"
	@echo "  make clean         Remove build artifacts"

install:
	uv venv
	uv pip install -r requirements.txt

dev:
	uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

test:
	uv run pytest tests/ -v --asyncio-mode=auto

lint:
	uv run ruff check .

format:
	uv run ruff format .

ingest:
	uv run python scripts/ingest_documents.py

index:
	uv run python scripts/build_index.py

evaluate:
	uv run python scripts/evaluate.py

migrate:
	uv run python scripts/migrate.py

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
