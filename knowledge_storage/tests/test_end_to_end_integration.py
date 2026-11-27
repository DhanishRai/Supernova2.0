"""Step 5 end-to-end integration tests covering all 15 acceptance criteria."""

from __future__ import annotations

from pathlib import Path

import mongomock
from fastapi import FastAPI

from api.routes import KnowledgeRAGService, register_routes
from tests.test_api import _SyncASGIClient
from examples.three_paper_research_dataset import build_three_paper_dataset
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.validator import OKFValidator
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import QdrantVectorStore
from rag.citation_builder import GroundedAnswerGenerator
from rag.embeddings import MockEmbedder


def test_full_three_paper_end_to_end_acceptance(tmp_path: Path):
    """Verify all 15 acceptance criteria across Member 1, 2, 3, and 4 contracts."""
    doc_set_id, documents, extractions = build_three_paper_dataset()

    # Criterion 7: OKF bundle validation
    bundle = KnowledgeBuilder().build_bundle(doc_set_id, documents, extractions)
    validation = OKFValidator().validate(bundle, strict_evidence=True)
    assert validation.is_valid is True
    assert len(bundle.documents) == 3

    # Criterion 1 & 2: Qdrant connection + Embedding generation
    embedder = MockEmbedder(dimension=768)
    qdrant_client = get_qdrant_client(in_memory=True)
    vector_store = QdrantVectorStore(client=qdrant_client, vector_size=768)
    evidence_store = EvidenceStore(storage_dir=tmp_path / "evidence")
    graph_store = GraphStore(storage_dir=tmp_path / "graphs")
    mongo_db = mongomock.MongoClient()["acceptance_db"]

    service = KnowledgeRAGService(
        vector_store=vector_store,
        evidence_store=evidence_store,
        graph_store=graph_store,
        mongo_db=mongo_db,
        embedder=embedder,
        answer_generator=GroundedAnswerGenerator(mock_mode=True),
    )

    host_app = FastAPI(title="Resurrect 2026 Host App")
    register_routes(host_app, service=service)
    client = _SyncASGIClient(host_app)

    # Criterion 15 (1/6): POST /api/knowledge/store (multiple document ingestion)
    store_resp = client.post(
        "/api/knowledge/store",
        json={"bundle": bundle.model_dump(mode="json"), "strict_evidence": True},
    )
    assert store_resp.status_code == 200
    store_data = store_resp.json()
    assert len(store_data["document_ids"]) == 3
    assert store_data["chunks_indexed"] == 6
    assert store_data["entities_indexed"] == len(bundle.all_entities())

    # Criterion 5: Duplicate prevention on retry
    retry_resp = client.post(
        "/api/knowledge/store",
        json={"bundle": bundle.model_dump(mode="json"), "strict_evidence": True},
    )
    assert retry_resp.status_code == 200
    assert vector_store.count_points(vector_store.collections.chunks) == 6
    assert vector_store.count_points(vector_store.collections.structured_knowledge) == len(
        bundle.all_entities()
    )

    # Criterion 6: MongoDB persistence
    assert len(service.doc_repo.list_by_document_set(doc_set_id)) == 3
    assert service.bundle_repo.get_by_document_set(doc_set_id) is not None
    assert service.snapshot_repo.get_latest_for_document_set(doc_set_id) is not None

    # Criterion 8 & 9: NetworkX graph generation + persistence/loading after restart
    restarted_graph_store = GraphStore(
        storage_dir=tmp_path / "graphs",
        snapshot_repo=service.snapshot_repo,
    )
    reloaded_graph = restarted_graph_store.load(doc_set_id, bypass_cache=True)
    assert reloaded_graph.number_of_nodes() == store_data["graph_nodes"]
    assert reloaded_graph.number_of_edges() == store_data["graph_edges"]

    # Criterion 10 & 15 (3/6): GET /api/knowledge/graph/{document_set_id} (React Flow export)
    rf_resp = client.get(f"/api/knowledge/graph/{doc_set_id}")
    assert rf_resp.status_code == 200
    rf_data = rf_resp.json()
    assert len(rf_data["nodes"]) == store_data["graph_nodes"]
    assert len(rf_data["edges"]) == store_data["graph_edges"]
    assert all("position" in n and "label" in n["data"] for n in rf_data["nodes"])

    # Criterion 11 & 15 (4/6): GET /api/knowledge/documents/{document_id}
    doc_resp = client.get("/api/knowledge/documents/paper_eval_2025")
    assert doc_resp.status_code == 200
    doc_data = doc_resp.json()
    assert doc_data["document"]["document_id"] == "paper_eval_2025"
    assert len(doc_data["evidence_chunks"]) == 2

    # Criterion 3, 4, 12, 13 & 15 (2/6): Cross-document RAG query + citation page accuracy
    query_resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "How do Graph RAG and citation verification prevent hallucinations?",
            "document_set_id": doc_set_id,
            "top_k": 6,
            "graph_hops": 1,
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert q_data["grounded"] is True
    assert q_data["insufficient_evidence"] is False
    assert len(q_data["citations"]) >= 1
    cited_pages = {c["chunk_id"]: c["page_number"] for c in q_data["citations"]}
    expected_pages = {
        "p1_c1": 1,
        "p1_c2": 3,
        "p2_c1": 2,
        "p2_c2": 5,
        "p3_c1": 4,
        "p3_c2": 9,
    }
    for cid, page in cited_pages.items():
        assert page == expected_pages[cid]

    # Criterion 14: Missing-evidence handling
    missing_resp = client.post(
        "/api/knowledge/query",
        json={
            "question": "What is the melting point of tungsten?",
            "document_set_id": "non_existent_document_set",
        },
    )
    assert missing_resp.status_code == 200
    assert missing_resp.json()["insufficient_evidence"] is True
    assert missing_resp.json()["grounded"] is False
    assert missing_resp.json()["citations"] == []

    # Criterion 15 (5/6): POST /api/knowledge/retrieve (Research gap retrieval)
    gap_resp = client.post(
        "/api/knowledge/retrieve",
        json={
            "question": "Cross-Paper Contradiction Detection research gap",
            "document_set_id": doc_set_id,
            "top_k": 4,
        },
    )
    assert gap_resp.status_code == 200
    gap_data = gap_resp.json()
    assert gap_data["has_evidence"] is True
    assert any(
        sk["entity_type"] == "research_gap" for sk in gap_data["structured_knowledge"]
    )

    # Criterion 15 (6/6): POST /api/knowledge/graph/update
    update_resp = client.post(
        "/api/knowledge/graph/update",
        json={
            "document_set_id": doc_set_id,
            "documents": [],
            "extractions": [
                {
                    "document_id": "paper_eval_2025",
                    "concepts": [
                        {
                            "name": "Automated Contradiction Audit",
                            "description": "Cross-checking claims across papers.",
                            "evidence_references": ["p3_c2"],
                        }
                    ],
                }
            ],
        },
    )
    assert update_resp.status_code == 200
    assert update_resp.json()["graph_nodes"] == store_data["graph_nodes"] + 1

