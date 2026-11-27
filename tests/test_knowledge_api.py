"""Step 5 Testing: FastAPI Knowledge API validation using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import build_service_from_env, register_routes
from examples.fraud_detection_mock_dataset import build_fraud_detection_dataset


def _build_mock_client(monkeypatch, tmp_path: Path) -> tuple[FastAPI, TestClient]:
    """Create a coordinated host FastAPI app with MOCK_MODE=true and no credentials."""
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.setenv("EVIDENCE_STORAGE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("GRAPH_STORAGE_DIR", str(tmp_path / "graphs"))

    host_app = FastAPI(title="Host Research Platform API")
    service = build_service_from_env()
    register_routes(host_app, service=service)
    return host_app, TestClient(host_app)


def test_1_all_six_endpoints_registered(monkeypatch, tmp_path: Path):
    """Verify every required /api/knowledge/* endpoint is registered on the host app."""
    host_app, _ = _build_mock_client(monkeypatch, tmp_path)
    paths = host_app.openapi()["paths"]
    registered = {
        (path, method.upper())
        for path, ops in paths.items()
        for method in ops.keys()
    }
    expected = {
        ("/api/knowledge/store", "POST"),
        ("/api/knowledge/query", "POST"),
        ("/api/knowledge/graph/{document_set_id}", "GET"),
        ("/api/knowledge/documents/{document_id}", "GET"),
        ("/api/knowledge/retrieve", "POST"),
        ("/api/knowledge/graph/update", "POST"),
    }
    assert expected <= registered


def test_2_and_4_pydantic_validation_and_error_safety(monkeypatch, tmp_path: Path):
    """Verify Pydantic validation (422) and ensure errors never expose API credentials."""
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key-12345")
    monkeypatch.setenv("QDRANT_API_KEY", "super-secret-qdrant-key-67890")
    host_app = FastAPI()
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("EVIDENCE_STORAGE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("GRAPH_STORAGE_DIR", str(tmp_path / "graphs"))
    register_routes(host_app, service=build_service_from_env())
    client = TestClient(host_app)

    # Empty question fails Pydantic validation
    bad_query = client.post("/api/knowledge/query", json={"question": ""})
    assert bad_query.status_code == 422
    assert "super-secret-gemini-key-12345" not in bad_query.text
    assert "super-secret-qdrant-key-67890" not in bad_query.text

    # Missing bundle and document_set_id fails validation
    bad_store = client.post("/api/knowledge/store", json={"documents": [], "extractions": []})
    assert bad_store.status_code == 422
    assert "super-secret-gemini-key-12345" not in bad_store.text


def test_3_7_8_9_10_12_full_api_workflow_in_mock_mode(monkeypatch, tmp_path: Path):
    """Test all 6 endpoints end-to-end in mock mode with fraud detection papers."""
    _, client = _build_mock_client(monkeypatch, tmp_path)
    doc_set_id, docs, exts = build_fraud_detection_dataset()

    # 1. POST /api/knowledge/store
    store_resp = client.post(
        "/api/knowledge/store",
        json={
            "document_set_id": doc_set_id,
            "documents": [d.model_dump(mode="json") for d in docs],
            "extractions": [e.model_dump(mode="json") for e in exts],
            "strict_evidence": True,
        },
    )
    assert store_resp.status_code == 200
    store_data = store_resp.json()
    assert store_data["document_set_id"] == doc_set_id
    assert len(store_data["document_ids"]) == 3
    assert store_data["chunks_indexed"] == 6
    assert store_data["entities_indexed"] == 10
    assert store_data["graph_nodes"] == 13
    assert store_data["graph_edges"] == 13

    # Also store an unrelated document_set_id to verify document_set_id filtering
    client.post(
        "/api/knowledge/store",
        json={
            "document_set_id": "set_other_domain",
            "documents": [
                {
                    "document_id": "other_doc_1",
                    "document_set_id": "set_other_domain",
                    "file_name": "other.pdf",
                    "title": "Marine Biology Survey",
                    "chunks": [
                        {
                            "document_id": "other_doc_1",
                            "document_set_id": "set_other_domain",
                            "chunk_id": "other_c1",
                            "text": "Coral reefs depend on symbiotic dinoflagellates.",
                            "page_number": 1,
                            "file_name": "other.pdf",
                        }
                    ],
                }
            ],
            "extractions": [
                {
                    "document_id": "other_doc_1",
                    "concepts": [{"name": "Coral Symbiosis", "evidence_references": ["other_c1"]}],
                }
            ],
        },
    )

    # 2. POST /api/knowledge/query (with document_set_id filtering & citation structure)
    query_resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "How do Heterogeneous Graph Neural Networks detect fraud rings?",
            "document_set_id": doc_set_id,
            "top_k": 4,
            "graph_hops": 1,
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert q_data["grounded"] is True
    assert q_data["insufficient_evidence"] is False
    assert len(q_data["citations"]) >= 1
    for cit in q_data["citations"]:
        assert cit["document_set_id"] == doc_set_id
        assert {
            "marker",
            "document_id",
            "document_set_id",
            "chunk_id",
            "file_name",
            "page_number",
            "original_passage",
            "score",
        } <= set(cit.keys())

    # 3. GET /api/knowledge/graph/{document_set_id} (React Flow format)
    graph_resp = client.get(f"/api/knowledge/graph/{doc_set_id}")
    assert graph_resp.status_code == 200
    rf_data = graph_resp.json()
    assert len(rf_data["nodes"]) == 13
    assert len(rf_data["edges"]) == 13
    assert {"id", "type", "position", "data"} <= set(rf_data["nodes"][0].keys())
    assert "label" in rf_data["nodes"][0]["data"]
    assert {"id", "source", "target", "type", "label"} <= set(rf_data["edges"][0].keys())

    # 4. GET /api/knowledge/documents/{document_id}
    doc_resp = client.get("/api/knowledge/documents/fraud_gnn_2024")
    assert doc_resp.status_code == 200
    doc_data = doc_resp.json()
    assert doc_data["document"]["document_id"] == "fraud_gnn_2024"
    assert len(doc_data["evidence_chunks"]) == 2

    # 5. POST /api/knowledge/retrieve
    ret_resp = client.post(
        "/api/knowledge/retrieve",
        json={
            "question": "Adversarial Concept Drift research gap",
            "document_set_id": doc_set_id,
            "top_k": 4,
        },
    )
    assert ret_resp.status_code == 200
    ret_data = ret_resp.json()
    assert ret_data["has_evidence"] is True
    assert all(c["evidence"]["document_set_id"] == doc_set_id for c in ret_data["retrieved_chunks"])
    assert len(ret_data["citations"]) >= 1

    # 6. POST /api/knowledge/graph/update
    upd_resp = client.post(
        "/api/knowledge/graph/update",
        json={
            "document_set_id": doc_set_id,
            "documents": [],
            "extractions": [
                {
                    "document_id": "fraud_xai_2025",
                    "concepts": [
                        {
                            "name": "Adversarial Robustness",
                            "description": "Defending fraud models against evasion.",
                            "evidence_references": ["fx_c2"],
                        }
                    ],
                }
            ],
        },
    )
    assert upd_resp.status_code == 200
    upd_data = upd_resp.json()
    assert upd_data["graph_nodes"] == 14
    assert len(upd_data["react_flow"]["nodes"]) == 14


def test_5_and_6_missing_document_and_empty_retrieval(monkeypatch, tmp_path: Path):
    """Verify 404 for missing document and insufficient-evidence / empty retrieval."""
    _, client = _build_mock_client(monkeypatch, tmp_path)

    # Missing document -> 404
    missing_doc = client.get("/api/knowledge/documents/nonexistent_paper_999")
    assert missing_doc.status_code == 404

    # Empty retrieval -> 200 with has_evidence=False
    empty_ret = client.post(
        "/api/knowledge/retrieve",
        json={
            "question": "Any topic",
            "document_set_id": "empty_set_123",
        },
    )
    assert empty_ret.status_code == 200
    assert empty_ret.json()["has_evidence"] is False
    assert empty_ret.json()["retrieved_chunks"] == []
    assert empty_ret.json()["citations"] == []

    # Empty query -> 200 with insufficient_evidence=True
    empty_query = client.post(
        "/api/knowledge/query",
        json={
            "question": "Any topic",
            "document_set_id": "empty_set_123",
        },
    )
    assert empty_query.status_code == 200
    assert empty_query.json()["insufficient_evidence"] is True
    assert empty_query.json()["grounded"] is False
    assert empty_query.json()["citations"] == []
