"""Tests for FastAPI startup, health check, CORS, and module imports."""

from __future__ import annotations

import importlib

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import db_manager
from backend.main import create_app


def test_all_backend_modules_import_cleanly() -> None:
    """Verify that all Stage 1 backend modules import without errors."""
    modules = [
        "backend.config",
        "backend.database",
        "backend.main",
        "backend.api",
        "backend.api.document_routes",
        "backend.models",
        "backend.models.document",
        "backend.models.schemas",
        "backend.services",
        "backend.services.document_service",
        "backend.services.processing_service",
        "backend.document_processing",
        "backend.document_processing.pdf_extractor",
        "backend.document_processing.ocr_processor",
        "backend.document_processing.text_cleaner",
        "backend.document_processing.section_detector",
        "backend.document_processing.chunker",
        "backend.document_processing.metadata_extractor",
        "backend.document_processing.duplicate_detector",
    ]
    for module_name in modules:
        imported = importlib.import_module(module_name)
        assert imported is not None


def test_health_endpoint_reports_app_and_db_separately(monkeypatch) -> None:
    """Verify GET /api/health returns separate app and database status."""
    monkeypatch.setattr(
        db_manager,
        "check_health",
        lambda: {
            "connected": True,
            "database": "rapid_knowledge_internalization",
            "status": "up",
            "error": None,
        },
    )
    monkeypatch.setattr(db_manager, "ensure_indexes", lambda: None)

    app = create_app(Settings())
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == {
        "connected": True,
        "database": "rapid_knowledge_internalization",
        "status": "up",
        "error": None,
    }


def test_health_endpoint_when_database_is_down(monkeypatch) -> None:
    """Verify GET /api/health still responds 200 with database.connected=False."""
    monkeypatch.setattr(
        db_manager,
        "check_health",
        lambda: {
            "connected": False,
            "database": "rapid_knowledge_internalization",
            "status": "down",
            "error": "connection refused",
        },
    )

    app = create_app(Settings())
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"]["connected"] is False
    assert payload["database"]["status"] == "down"
    assert payload["database"]["error"] == "connection refused"


def test_cors_headers_configured(monkeypatch) -> None:
    """Verify CORS headers are returned for allowed origins."""
    monkeypatch.setattr(
        db_manager,
        "check_health",
        lambda: {
            "connected": False,
            "database": "rapid_knowledge_internalization",
            "status": "down",
            "error": "not running",
        },
    )

    app = create_app(Settings(cors_origins=["http://localhost:3000"]))
    with TestClient(app) as client:
        response = client.options(
            "/api/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
