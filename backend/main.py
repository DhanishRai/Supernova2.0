"""FastAPI application entry point for Rapid Knowledge Internalization."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.document_routes import router as document_router
from backend.config import Settings, get_settings
from backend.database import db_manager
from backend.models.schemas import DatabaseHealth, ErrorResponse, HealthResponse


def configure_logging(log_level: str) -> None:
    """Configure structured application logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
        stream=sys.stdout,
        force=True,
    )


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown resources."""
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    db_manager.connect()
    health = db_manager.check_health()
    if health["connected"]:
        db_manager.ensure_indexes()
        logger.info("MongoDB connected and indexes verified")
    else:
        logger.warning(
            "MongoDB is not reachable at startup (%s); health endpoint will report degraded DB state",
            health["error"],
        )

    yield

    db_manager.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)
    application.include_router(document_router)

    @application.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["health"],
        summary="Check application and database health",
    )
    def health_check() -> HealthResponse:
        """Report application status and database connectivity separately."""
        db_status = db_manager.check_health()
        return HealthResponse(
            status="ok",
            service=app_settings.app_name,
            version=app_settings.app_version,
            environment=app_settings.app_env,
            database=DatabaseHealth(**db_status),
        )

    return application


def register_exception_handlers(application: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""

    @application.exception_handler(HTTPException)
    async def http_exception_handler(
        _request: Request, exc: HTTPException
    ) -> JSONResponse:
        payload = ErrorResponse(
            error="http_error",
            detail=str(exc.detail),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorResponse(
            error="validation_error",
            detail="Request validation failed",
            details=exc.errors(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled application exception: %s", exc)
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected internal error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )


app = create_app()
