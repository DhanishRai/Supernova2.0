"""Regression tests for Bug 1 (RAG grounding) and Bug 2 (graph update evidence preservation)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import build_service_from_env, register_routes


def _make_client(monkeypatch, tmp_path: Path) -> tuple[TestClient, object]:
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EVIDENCE_STORAGE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("GRAPH_STORAGE_DIR", str(tmp_path / "graphs"))

    app = FastAPI()
    service = build_service_from_env()
    register_routes(app, service=service)
    return TestClient(app), service


def _seed_single_passage(client: TestClient) -> None:
    resp = client.post(
        "/api/knowledge/store",
        json={
            "document_set_id": "set_fraud_reg",
            "documents": [
                {
                    "document_id": "fraud_gnn_2024",
                    "document_set_id": "set_fraud_reg",
                    "file_name": "chen_2024_gnn_fraud.pdf",
                    "title": "Heterogeneous GNNs for Credit Card Fraud Detection",
                    "chunks": [
                        {
                            "document_id": "fraud_gnn_2024",
                            "document_set_id": "set_fraud_reg",
                            "chunk_id": "fg_c1",
                            "text": "Credit card fraud rings share device fingerprints and merchant terminals.",
                            "page_number": 2,
                            "file_name": "chen_2024_gnn_fraud.pdf",
                            "section": "1. Introduction",
                        }
                    ],
                }
            ],
            "extractions": [
                {
                    "document_id": "fraud_gnn_2024",
                    "concepts": [
                        {
                            "name": "Heterogeneous Graph Neural Network",
                            "evidence_references": ["fg_c1"],
                        }
                    ],
                }
            ],
            "strict_evidence": True,
        },
    )
    assert resp.status_code == 200


def test_bug1_unsupported_question_returns_insufficient_evidence(monkeypatch, tmp_path: Path):
    """Passage about shared identifiers does NOT explain how GNNs detect fraud rings."""
    client, _ = _make_client(monkeypatch, tmp_path)
    _seed_single_passage(client)

    resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "How do Heterogeneous Graph Neural Networks detect fraud rings?",
            "document_set_id": "set_fraud_reg",
            "top_k": 4,
            "graph_hops": 1,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is False
    assert data["insufficient_evidence"] is True
    assert data["citations"] == []
    assert "insufficient evidence" in data["answer"].lower()


def test_bug1_answerable_question_from_same_passage_is_grounded(monkeypatch, tmp_path: Path):
    """Question directly supported by the passage returns grounded=True with verified citation."""
    client, _ = _make_client(monkeypatch, tmp_path)
    _seed_single_passage(client)

    resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "What identifiers can fraud rings share?",
            "document_set_id": "set_fraud_reg",
            "top_k": 4,
            "graph_hops": 1,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert data["insufficient_evidence"] is False
    assert len(data["citations"]) == 1
    assert data["citations"][0]["chunk_id"] == "fg_c1"
    assert data["citations"][0]["page_number"] == 2


def test_bug2_graph_update_preserves_resolved_evidence_and_rejects_invalid(
    monkeypatch, tmp_path: Path
):
    """Graph update resolves chunk_id from EvidenceStore and rejects nonexistent chunk_ids."""
    client, service = _make_client(monkeypatch, tmp_path)
    _seed_single_passage(client)

    # Valid graph update referencing existing chunk fg_c1
    upd_resp = client.post(
        "/api/knowledge/graph/update",
        json={
            "document_set_id": "set_fraud_reg",
            "documents": [],
            "extractions": [
                {
                    "document_id": "fraud_gnn_2024",
                    "concepts": [
                        {
                            "name": "Device Fingerprint Sharing",
                            "description": "Shared device identifiers across fraudulent cards.",
                            "evidence_references": ["fg_c1"],
                        }
                    ],
                }
            ],
            "strict_evidence": True,
        },
    )
    assert upd_resp.status_code == 200
    rf = upd_resp.json()["react_flow"]
    new_nodes = [n for n in rf["nodes"] if n["data"]["label"] == "Device Fingerprint Sharing"]
    assert len(new_nodes) == 1
    ev_refs = new_nodes[0]["data"]["evidence_references"]
    assert len(ev_refs) == 1
    assert ev_refs[0]["document_id"] == "fraud_gnn_2024"
    assert ev_refs[0]["chunk_id"] == "fg_c1"
    assert ev_refs[0]["page_number"] == 2
    assert "device fingerprints" in ev_refs[0]["original_passage"]

    # Also verify persisted graph snapshot on disk preserves the resolved evidence
    reloaded = service.graph_store.load("set_fraud_reg", bypass_cache=True)
    node_id = new_nodes[0]["id"]
    assert len(reloaded.nodes[node_id]["evidence_references"]) == 1

    # Invalid graph update with nonexistent chunk_id must be rejected (422)
    bad_upd = client.post(
        "/api/knowledge/graph/update",
        json={
            "document_set_id": "set_fraud_reg",
            "documents": [],
            "extractions": [
                {
                    "document_id": "fraud_gnn_2024",
                    "concepts": [
                        {
                            "name": "Ghost Concept",
                            "evidence_references": ["nonexistent_chunk_999"],
                        }
                    ],
                }
            ],
        },
    )
    assert bad_upd.status_code == 422
    assert "nonexistent_chunk_999" in bad_upd.text

