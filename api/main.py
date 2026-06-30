"""
FastAPI application factory and startup/shutdown lifecycle management.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.middleware import TracingMiddleware, RequestLogMiddleware
from api.routes import router
from config.constants import API_V1_PREFIX
from config.logging import configure_logging, get_logger
from config.settings import get_settings
from database.postgres import create_all_tables, dispose_engine
from database.redis import close_redis, redis_health_check
from database.qdrant import ensure_collection, qdrant_health_check

settings = get_settings()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown events."""
    # ── Startup ────────────────────────────────────────────────────────────────
    configure_logging(log_level=settings.log_level, json_logs=settings.app_env == "production")
    logger.info("orion_rag_starting", env=settings.app_env, version=settings.app_version)

    # Initialize database tables
    await create_all_tables()
    logger.info("database_tables_ready")

    # Ensure Qdrant collection exists
    await ensure_collection()
    logger.info("qdrant_collection_ready")

    yield

    # ── Shutdown ───────────────────────────────────────────────────────────────
    logger.info("orion_rag_shutting_down")
    await dispose_engine()
    await close_redis()
    logger.info("orion_rag_shutdown_complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="ORION RAG Studio API",
        description="Enterprise-grade Retrieval-Augmented Generation Pipeline",
        version=settings.app_version,
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url="/redoc" if settings.app_env != "production" else None,
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:3001"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Custom Middleware ──────────────────────────────────────────────────────
    app.add_middleware(TracingMiddleware)
    app.add_middleware(RequestLogMiddleware)

    # ── Routers ────────────────────────────────────────────────────────────────
    app.include_router(router, prefix=API_V1_PREFIX)

    # ── Exception Handlers ─────────────────────────────────────────────────────
    from core.exceptions import (
        AuthenticationError,
        LowConfidenceError,
        QueryTooLongError,
        RAGBaseError,
    )

    @app.exception_handler(RAGBaseError)
    async def rag_error_handler(request, exc: RAGBaseError):
        return JSONResponse(
            status_code=400,
            content={"error": exc.code, "message": exc.message},
        )

    @app.exception_handler(AuthenticationError)
    async def auth_error_handler(request, exc: AuthenticationError):
        return JSONResponse(
            status_code=401,
            content={"error": exc.code, "message": exc.message},
        )

    return app


app = create_app()
