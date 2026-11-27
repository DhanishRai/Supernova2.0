"""End-to-end tests for Stage 5 background processing, status, and document APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.api.document_routes import get_app_settings, get_database_manager
from backend.config import Settings
from backend.main import create_app
from backend.models.schemas import ProcessedChunk


class FakeCursor:
    """In-memory cursor supporting sort, skip, and limit."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, field: str, direction: int) -> FakeCursor:
        self._docs = sorted(
            self._docs,
            key=lambda d: d.get(field) or "",
            reverse=(direction == -1),
        )
        return self

    def skip(self, count: int) -> FakeCursor:
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int) -> FakeCursor:
        self._docs = self._docs[:count]
        return self

    def __iter__(self):
        return iter([dict(d) for d in self._docs])


class InMemoryCollection:
    """In-memory MongoDB collection supporting Stage 5 CRUD operations."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []

    def insert_one(self, doc: dict[str, Any]) -> None:
        self.docs.append(dict(doc))

    def insert_many(self, docs: list[dict[str, Any]]) -> None:
        for doc in docs:
            self.docs.append(dict(doc))

    def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    def find(self, query: dict[str, Any]) -> FakeCursor:
        matched = [
            dict(doc)
            for doc in self.docs
            if all(doc.get(k) == v for k, v in query.items())
        ]
        return FakeCursor(matched)

    def count_documents(self, query: dict[str, Any]) -> int:
        return sum(
            1 for doc in self.docs if all(doc.get(k) == v for k, v in query.items())
        )

    def find_one_and_update(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        return_document: bool = False,
    ) -> dict[str, Any] | None:
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                if "$set" in update:
                    doc.update(update["$set"])
                return dict(doc) if return_document else None
        return None

    def delete_many(self, query: dict[str, Any]) -> None:
        self.docs = [
            doc
            for doc in self.docs
            if not all(doc.get(k) == v for k, v in query.items())
        ]


class InMemoryDatabaseManager:
    """In-memory DatabaseManager for full Stage 5 API workflow tests."""

    def __init__(self) -> None:
        self._collections = {
            "documents": InMemoryCollection(),
            "chunks": InMemoryCollection(),
        }

    def connect(self) -> None:
        return None

    def close(self) -> None:
        return None

    def ensure_indexes(self) -> None:
        return None

    def check_health(self) -> dict[str, Any]:
        return {
            "connected": True,
            "database": "test_db",
            "status": "up",
            "error": None,
        }

    def get_collection(self, name: str) -> InMemoryCollection:
        return self._collections[name]


def _make_pdf(path_title: str, body: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), body)
    doc.set_metadata({"title": path_title, "author": "Jane Doe"})
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture()
def workflow_client(tmp_path: Path):
    """Provide TestClient backed by temporary directories and in-memory MongoDB."""
    settings = Settings(
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        chunk_size=500,
        chunk_overlap=50,
        ocr_enabled=False,
    )
    fake_db = InMemoryDatabaseManager()
    app = create_app(settings)
    app.dependency_overrides[get_database_manager] = lambda: fake_db
    app.dependency_overrides[get_app_settings] = lambda: settings

    with TestClient(app) as client:
        yield client, fake_db, settings


def test_complete_upload_process_status_and_retrieval_flow(workflow_client) -> None:
    """End-to-end flow: upload 2 PDFs -> process -> status -> details -> chunks -> list -> duplicate."""
    client, fake_db, settings = workflow_client
    pdf1 = _make_pdf("Paper One", "Abstract\nFirst paper abstract.\n\nMethodology\nMethod one.")
    pdf2 = _make_pdf("Paper Two", "Abstract\nSecond paper abstract.\n\nResults\nResult two.")

    # 1 & 2. Upload two PDFs and receive document IDs
    upload_resp = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("paper1.pdf", pdf1, "application/pdf")),
            ("files", ("paper2.pdf", pdf2, "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 200
    upload_body = upload_resp.json()
    assert upload_body["total_uploaded"] == 2
    doc_ids = [item["document_id"] for item in upload_body["documents"]]

    # 3. Initiate processing
    process_resp = client.post(
        "/api/documents/process",
        json={"document_ids": doc_ids},
    )
    assert process_resp.status_code == 202
    process_body = process_resp.json()
    assert all(item["queued"] is True for item in process_body["documents"])

    # 4. Check processing status
    for doc_id in doc_ids:
        status_resp = client.get(f"/api/documents/status/{doc_id}")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["document_id"] == doc_id
        assert status_data["status"] == "completed"
        assert status_data["progress"] == 100
        assert status_data["error_message"] is None

    # 5. Retrieve processed document details
    detail_resp = client.get(f"/api/documents/{doc_ids[0]}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["document_title"] == "Paper One"
    assert detail["authors"] == ["Jane Doe"]
    assert detail["chunk_count"] == 2
    assert Path(detail["processed_file_path"]).exists()

    # 6. Retrieve structured chunks
    chunks_resp = client.get(f"/api/documents/{doc_ids[0]}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert len(chunks) == 2
    for chunk in chunks:
        ProcessedChunk.model_validate(chunk)

    # 7. Paginated document listing
    list_resp = client.get("/api/documents?skip=0&limit=1")
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["total"] == 2
    assert list_body["limit"] == 1
    assert list_body["skip"] == 0
    assert len(list_body["documents"]) == 1

    # 8. Idempotent re-process of completed document does not duplicate chunks
    reprocess_resp = client.post(
        "/api/documents/process",
        json={"document_ids": [doc_ids[0]]},
    )
    assert reprocess_resp.status_code == 202
    assert reprocess_resp.json()["documents"][0]["queued"] is False
    assert fake_db.get_collection("chunks").count_documents({"document_id": doc_ids[0]}) == 2

    # 9. Duplicate upload detection still returns existing document_id
    dup_resp = client.post(
        "/api/documents/upload",
        files=[("files", ("paper1_dup.pdf", pdf1, "application/pdf"))],
    )
    assert dup_resp.status_code == 200
    dup_body = dup_resp.json()
    assert dup_body["total_duplicates"] == 1
    assert dup_body["documents"][0]["document_id"] == doc_ids[0]


def test_retry_failed_processing_preserves_pdf_and_avoids_duplicate_chunks(
    workflow_client, monkeypatch
) -> None:
    """Failed processing records error_message, preserves PDF, and succeeds on retry."""
    client, fake_db, _settings = workflow_client
    pdf_bytes = _make_pdf("Retry Paper", "Introduction\nContent that will succeed on retry.")

    upload_resp = client.post(
        "/api/documents/upload",
        files=[("files", ("retry.pdf", pdf_bytes, "application/pdf"))],
    ).json()
    doc_id = upload_resp["documents"][0]["document_id"]
    stored_path = Path(
        fake_db.get_collection("documents").find_one({"document_id": doc_id})["stored_file_path"]
    )

    from backend.document_processing.pdf_extractor import PDFExtractor

    original_extract = PDFExtractor.extract

    def fail_once(_self, _path, document_id=None):
        raise RuntimeError("Transient extraction failure")

    monkeypatch.setattr(PDFExtractor, "extract", fail_once)

    resp_fail = client.post("/api/documents/process", json={"document_ids": [doc_id]})
    assert resp_fail.status_code == 202

    status_failed = client.get(f"/api/documents/status/{doc_id}").json()
    assert status_failed["status"] == "failed"
    assert "Transient extraction failure" in status_failed["error_message"]
    assert stored_path.exists()

    # Restore extractor and retry
    monkeypatch.setattr(PDFExtractor, "extract", original_extract)
    resp_retry = client.post("/api/documents/process", json={"document_ids": [doc_id]})
    assert resp_retry.status_code == 202
    assert resp_retry.json()["documents"][0]["queued"] is True

    status_ok = client.get(f"/api/documents/status/{doc_id}").json()
    assert status_ok["status"] == "completed"
    assert status_ok["error_message"] is None
    assert fake_db.get_collection("chunks").count_documents({"document_id": doc_id}) == 1


def test_process_error_handling_cases(workflow_client) -> None:
    """Verify 404, 400, and 409 handling for missing, invalid, and concurrent requests."""
    client, fake_db, _settings = workflow_client

    # Unknown document ID
    not_found = client.post(
        "/api/documents/process",
        json={"document_ids": ["doc_does_not_exist"]},
    )
    assert not_found.status_code == 404

    # Blank document ID
    invalid = client.post(
        "/api/documents/process",
        json={"document_ids": ["   "]},
    )
    assert invalid.status_code == 400

    # Status of missing document
    assert client.get("/api/documents/status/doc_missing").status_code == 404

    # Upload a PDF, then simulate simultaneous processing conflict (409) and missing file (404)
    pdf_bytes = _make_pdf("Conflict Paper", "Abstract\nConflict test.")
    doc_id = client.post(
        "/api/documents/upload",
        files=[("files", ("conflict.pdf", pdf_bytes, "application/pdf"))],
    ).json()["documents"][0]["document_id"]

    fake_db.get_collection("documents").find_one_and_update(
        {"document_id": doc_id},
        {"$set": {"status": "processing"}},
        return_document=True,
    )
    conflict = client.post("/api/documents/process", json={"document_ids": [doc_id]})
    assert conflict.status_code == 409

    # Missing file on disk
    stored_path = Path(
        fake_db.get_collection("documents").find_one({"document_id": doc_id})["stored_file_path"]
    )
    stored_path.unlink()
    fake_db.get_collection("documents").find_one_and_update(
        {"document_id": doc_id},
        {"$set": {"status": "uploaded"}},
        return_document=True,
    )
    missing_file = client.post("/api/documents/process", json={"document_ids": [doc_id]})
    assert missing_file.status_code == 404
