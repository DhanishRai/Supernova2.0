"""Unit tests for multi-PDF upload, validation, and duplicate detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pymongo.errors import PyMongoError

from backend.api.document_routes import get_app_settings, get_database_manager
from backend.config import Settings
from backend.main import create_app


class FakeCollection:
    """In-memory mock of a PyMongo collection for unit testing."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []

    def insert_one(self, doc: dict[str, Any]) -> None:
        self.docs.append(dict(doc))

    def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None


class FailingCollection:
    """Mock PyMongo collection that raises PyMongoError on every operation."""

    def insert_one(self, _doc: dict[str, Any]) -> None:
        raise PyMongoError("Simulated MongoDB write failure")

    def find_one(self, _query: dict[str, Any]) -> dict[str, Any] | None:
        raise PyMongoError("Simulated MongoDB read failure")


class FakeDatabaseManager:
    """In-memory DatabaseManager replacement for isolated upload tests."""

    def __init__(self, failing: bool = False) -> None:
        self._collections: dict[str, Any] = {
            "documents": FailingCollection() if failing else FakeCollection(),
            "chunks": FailingCollection() if failing else FakeCollection(),
        }

    def connect(self) -> None:
        return None

    def close(self) -> None:
        return None

    def ensure_indexes(self) -> None:
        return None

    def check_health(self) -> dict[str, Any]:
        return {
            "connected": not isinstance(self._collections["documents"], FailingCollection),
            "database": "test_db",
            "status": "up",
            "error": None,
        }

    def get_collection(self, name: str) -> Any:
        return self._collections[name]


def _make_valid_pdf(text: str = "Sample PDF content") -> bytes:
    """Create a minimal valid in-memory PDF using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture()
def upload_client(tmp_path: Path):
    """Provide a FastAPI TestClient wired with temp storage and fake MongoDB."""
    settings = Settings(
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        max_file_size_mb=1,
    )
    fake_db = FakeDatabaseManager()
    app = create_app(settings)
    app.dependency_overrides[get_database_manager] = lambda: fake_db
    app.dependency_overrides[get_app_settings] = lambda: settings

    with TestClient(app) as client:
        yield client, fake_db, settings


def test_upload_single_pdf(upload_client) -> None:
    """Single valid PDF uploads, stores on disk, and records metadata."""
    client, fake_db, settings = upload_client
    pdf_bytes = _make_valid_pdf("Paper One")

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("paper1.pdf", pdf_bytes, "application/pdf"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Upload completed"
    assert body["total_uploaded"] == 1
    assert body["total_duplicates"] == 0
    assert body["total_failed"] == 0
    assert len(body["documents"]) == 1

    item = body["documents"][0]
    assert item["document_id"].startswith("doc_")
    assert item["file_name"] == "paper1.pdf"
    assert item["status"] == "uploaded"
    assert item["duplicate"] is False

    stored_files = list(settings.upload_dir.glob("*.pdf"))
    assert len(stored_files) == 1
    assert item["document_id"] in stored_files[0].name

    saved_meta = fake_db.get_collection("documents").find_one(
        {"document_id": item["document_id"]}
    )
    assert saved_meta is not None
    assert saved_meta["stored_file_path"] == str(stored_files[0])
    assert saved_meta["file_size"] == len(pdf_bytes)
    assert saved_meta["page_count"] == 1
    assert saved_meta["status"] == "uploaded"


def test_upload_multiple_pdfs(upload_client) -> None:
    """Multiple valid PDFs upload in a single request."""
    client, _fake_db, settings = upload_client
    pdf1 = _make_valid_pdf("First document")
    pdf2 = _make_valid_pdf("Second document")

    response = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("doc1.pdf", pdf1, "application/pdf")),
            ("files", ("doc2.pdf", pdf2, "application/pdf")),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_uploaded"] == 2
    assert body["total_duplicates"] == 0
    assert body["total_failed"] == 0
    assert len(body["documents"]) == 2
    assert body["documents"][0]["document_id"] != body["documents"][1]["document_id"]
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 2


def test_upload_rejects_invalid_extension(upload_client) -> None:
    """Files without a .pdf extension are rejected."""
    client, _fake_db, settings = upload_client
    pdf_bytes = _make_valid_pdf("Actually a PDF")

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.txt", pdf_bytes, "application/pdf"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_uploaded"] == 0
    assert body["total_failed"] == 1
    assert body["documents"][0]["status"] == "failed"
    assert body["documents"][0]["document_id"] is None
    assert "extension" in body["documents"][0]["error"].lower()
    assert list(settings.upload_dir.glob("*")) == []


def test_upload_rejects_invalid_mime_type(upload_client) -> None:
    """Files with non-PDF MIME types are rejected."""
    client, _fake_db, settings = upload_client
    pdf_bytes = _make_valid_pdf("Valid PDF bytes")

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("paper.pdf", pdf_bytes, "text/plain"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_uploaded"] == 0
    assert body["total_failed"] == 1
    assert body["documents"][0]["status"] == "failed"
    assert "mime" in body["documents"][0]["error"].lower()
    assert list(settings.upload_dir.glob("*")) == []


def test_upload_rejects_empty_pdf(upload_client) -> None:
    """Zero-byte PDFs are rejected."""
    client, _fake_db, _settings = upload_client

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("empty.pdf", b"", "application/pdf"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_failed"] == 1
    assert body["documents"][0]["status"] == "failed"
    assert "empty" in body["documents"][0]["error"].lower()


def test_upload_rejects_corrupted_pdf(upload_client) -> None:
    """Corrupted PDFs with %PDF- header but invalid structure are rejected."""
    client, _fake_db, _settings = upload_client

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("broken.pdf", b"%PDF-1.4\ncorrupted-bytes", "application/pdf"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_failed"] == 1
    assert body["documents"][0]["status"] == "failed"
    assert "corrupted" in body["documents"][0]["error"].lower()


def test_upload_rejects_oversized_pdf(upload_client) -> None:
    """PDFs exceeding MAX_FILE_SIZE_MB are rejected."""
    client, _fake_db, settings = upload_client
    oversized_bytes = b"%PDF-1.4\n" + (b"0" * (settings.max_file_size_bytes + 100))

    response = client.post(
        "/api/documents/upload",
        files=[("files", ("huge.pdf", oversized_bytes, "application/pdf"))],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_failed"] == 1
    assert body["documents"][0]["status"] == "failed"
    assert "maximum allowed size" in body["documents"][0]["error"].lower()


def test_upload_detects_duplicate_pdf(upload_client) -> None:
    """Uploading identical PDF content returns existing document_id and duplicate=True."""
    client, fake_db, settings = upload_client
    pdf_bytes = _make_valid_pdf("Identical content")

    first = client.post(
        "/api/documents/upload",
        files=[("files", ("paper_a.pdf", pdf_bytes, "application/pdf"))],
    ).json()
    first_id = first["documents"][0]["document_id"]

    second_resp = client.post(
        "/api/documents/upload",
        files=[("files", ("paper_a_copy.pdf", pdf_bytes, "application/pdf"))],
    )
    assert second_resp.status_code == 200
    second = second_resp.json()

    assert second["total_uploaded"] == 0
    assert second["total_duplicates"] == 1
    assert second["total_failed"] == 0
    assert second["documents"][0]["document_id"] == first_id
    assert second["documents"][0]["duplicate"] is True
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 1
    assert len(fake_db.get_collection("documents").docs) == 1


def test_upload_duplicate_filename_with_different_content(upload_client) -> None:
    """Same filename with different content creates distinct documents without overwriting."""
    client, _fake_db, settings = upload_client
    pdf_v1 = _make_valid_pdf("Version 1 content")
    pdf_v2 = _make_valid_pdf("Version 2 content")

    resp1 = client.post(
        "/api/documents/upload",
        files=[("files", ("report.pdf", pdf_v1, "application/pdf"))],
    ).json()
    resp2 = client.post(
        "/api/documents/upload",
        files=[("files", ("report.pdf", pdf_v2, "application/pdf"))],
    ).json()

    id1 = resp1["documents"][0]["document_id"]
    id2 = resp2["documents"][0]["document_id"]
    assert id1 != id2
    assert resp2["total_uploaded"] == 1
    assert resp2["total_duplicates"] == 0
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 2


def test_upload_handles_mongodb_failure_gracefully(tmp_path: Path) -> None:
    """MongoDB errors return HTTP 503 and do not leave orphaned files on disk."""
    settings = Settings(
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        max_file_size_mb=1,
    )
    failing_db = FakeDatabaseManager(failing=True)
    app = create_app(settings)
    app.dependency_overrides[get_database_manager] = lambda: failing_db
    app.dependency_overrides[get_app_settings] = lambda: settings

    pdf_bytes = _make_valid_pdf("DB failure test")
    with TestClient(app) as client:
        response = client.post(
            "/api/documents/upload",
            files=[("files", ("paper.pdf", pdf_bytes, "application/pdf"))],
        )

    assert response.status_code == 503
    payload = response.json()
    assert payload["error"] == "http_error"
    assert "database" in payload["detail"].lower()
    assert list(settings.upload_dir.glob("*.pdf")) == []
