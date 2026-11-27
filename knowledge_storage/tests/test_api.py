"""API tests for all 6 Step 4 endpoints and coordinated route registration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import mongomock
from fastapi import FastAPI

from api.routes import KnowledgeRAGService, build_service_from_env, register_routes
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import QdrantVectorStore
from rag.citation_builder import GroundedAnswerGenerator
from rag.embeddings import MockEmbedder


class _SyncASGIClient:
    """Thin synchronous wrapper over httpx.ASGITransport (avoids Starlette 0.37 / Python 3.13 portal hang)."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self._app),
                base_url="http://testserver",
            ) as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_call())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


def _create_coordinated_test_client(tmp_path: Path) -> _SyncASGIClient:
    host_app = FastAPI(title="Host Application")
    embedder = MockEmbedder(dimension=768)
    service = KnowledgeRAGService(
        vector_store=QdrantVectorStore(client=get_qdrant_client(in_memory=True), vector_size=768),
        evidence_store=EvidenceStore(storage_dir=tmp_path / "evidence"),
        graph_store=GraphStore(storage_dir=tmp_path / "graphs"),
        mongo_db=mongomock.MongoClient()["api_test_db"],
        embedder=embedder,
        answer_generator=GroundedAnswerGenerator(mock_mode=True),
    )
    register_routes(host_app, service=service)
    return _SyncASGIClient(host_app)


def test_all_six_knowledge_endpoints(tmp_path: Path):
    client = _create_coordinated_test_client(tmp_path)

    # 1. POST /api/knowledge/store
    store_payload = {
        "document_set_id": "set_api",
        "documents": [
            {
                "document_id": "doc_1",
                "document_set_id": "set_api",
                "file_name": "paper1.pdf",
                "title": "Grounded RAG Infrastructure",
                "authors": ["Member 1", "Member 2"],
                "year": 2026,
                "chunks": [
                    {
                        "document_id": "doc_1",
                        "document_set_id": "set_api",
                        "chunk_id": "c_1",
                        "text": "Qdrant and NetworkX together enable citation-verified hybrid RAG.",
                        "page_number": 3,
                        "file_name": "paper1.pdf",
                        "section": "3. Architecture",
                    }
                ],
            }
        ],
        "extractions": [
            {
                "document_id": "doc_1",
                "concepts": [
                    {
                        "name": "Hybrid RAG",
                        "description": "Vector search plus knowledge graph traversal.",
                        "evidence_references": ["c_1"],
                    }
                ],
                "findings": [
                    {
                        "name": "Citation Verification",
                        "description": "Prevents fabricated references.",
                        "evidence_references": ["c_1"],
                    }
                ],
                "relationships": [
                    {
                        "source": "Hybrid RAG",
                        "target": "Citation Verification",
                        "relationship_type": "SUPPORTS",
                        "evidence_references": ["c_1"],
                    }
                ],
            }
        ],
        "strict_evidence": True,
    }
    store_resp = client.post("/api/knowledge/store", json=store_payload)
    assert store_resp.status_code == 200
    store_data = store_resp.json()
    assert store_data["chunks_indexed"] == 1
    assert store_data["entities_indexed"] == 2
    assert store_data["graph_nodes"] >= 3

    # 2. POST /api/knowledge/query
    query_resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "What enables citation-verified hybrid RAG?",
            "document_set_id": "set_api",
            "top_k": 4,
            "graph_hops": 1,
        },
    )
    assert query_resp.status_code == 200
    query_data = query_resp.json()
    assert query_data["grounded"] is True
    assert query_data["insufficient_evidence"] is False
    assert len(query_data["citations"]) >= 1
    assert query_data["citations"][0]["chunk_id"] == "c_1"

    # 3. GET /api/knowledge/graph/{document_set_id}
    graph_resp = client.get("/api/knowledge/graph/set_api")
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    assert len(graph_data["nodes"]) >= 3
    assert len(graph_data["edges"]) >= 1
    assert "position" in graph_data["nodes"][0]
    assert "label" in graph_data["nodes"][0]["data"]

    # 4. GET /api/knowledge/documents/{document_id}
    doc_resp = client.get("/api/knowledge/documents/doc_1")
    assert doc_resp.status_code == 200
    doc_data = doc_resp.json()
    assert doc_data["document"]["document_id"] == "doc_1"
    assert len(doc_data["evidence_chunks"]) == 1

    missing_doc = client.get("/api/knowledge/documents/unknown_doc")
    assert missing_doc.status_code == 404

    # 5. POST /api/knowledge/retrieve
    retrieve_resp = client.post(
        "/api/knowledge/retrieve",
        json={
            "question": "Hybrid RAG",
            "document_set_id": "set_api",
        },
    )
    assert retrieve_resp.status_code == 200
    retrieve_data = retrieve_resp.json()
    assert retrieve_data["has_evidence"] is True
    assert "ORIGINAL SOURCE EVIDENCE" in retrieve_data["grounded_context"]
    assert len(retrieve_data["citations"]) >= 1

    # 6. POST /api/knowledge/graph/update
    update_resp = client.post(
        "/api/knowledge/graph/update",
        json={
            "document_set_id": "set_api",
            "documents": [],
            "extractions": [
                {
                    "document_id": "doc_1",
                    "research_gaps": [
                        {
                            "name": "Multi-modal Evidence",
                            "description": "Extending grounding to tables and figures.",
                            "evidence_references": ["c_1"],
                        }
                    ],
                }
            ],
        },
    )
    assert update_resp.status_code == 200
    update_data = update_resp.json()
    assert update_data["graph_nodes"] == store_data["graph_nodes"] + 1


def test_mock_mode_builds_without_credentials(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("EVIDENCE_STORAGE_DIR", str(tmp_path / "ev"))
    monkeypatch.setenv("GRAPH_STORAGE_DIR", str(tmp_path / "gr"))
    svc = build_service_from_env()
    assert isinstance(svc.embedder, MockEmbedder)
