"""Complete MOCK TESTING MODE tests using MockQdrant, MockMongo, NetworkX, and Fraud Detection papers."""

from __future__ import annotations

from pathlib import Path

from api.routes import KnowledgeRAGService, build_service_from_env
from api.schemas import KnowledgeQueryRequest, StoreKnowledgeRequest
from examples.fraud_detection_mock_dataset import build_fraud_detection_dataset
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.mongo.mock_db import MockMongoDatabase
from knowledge.mongo.models import (
    DocumentMetadataRecord,
    KnowledgeBundleRecord,
    ProcessingStatus,
)
from knowledge.mongo.repositories import DocumentRepository, KnowledgeBundleRepository
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.qdrant import MockQdrantVectorStore, QdrantVectorStore, VectorStoreProtocol
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import deterministic_point_id
from rag.citation_builder import GroundedAnswerGenerator
from rag.embeddings import MockEmbedder


def test_mock_and_real_vector_stores_share_common_interface():
    mock_store = MockQdrantVectorStore(vector_size=768)
    real_store = QdrantVectorStore(client=get_qdrant_client(in_memory=True), vector_size=768)
    assert isinstance(mock_store, VectorStoreProtocol)
    assert isinstance(real_store, VectorStoreProtocol)


def test_mock_qdrant_adapter_crud_search_and_filtering():
    embedder = MockEmbedder(dimension=768)
    store = MockQdrantVectorStore(vector_size=768)
    doc_set_id, docs, exts = build_fraud_detection_dataset()
    bundle = KnowledgeBuilder().build_bundle(doc_set_id, docs, exts)

    all_chunks = [c for d in docs for c in d.chunks]
    vecs = embedder.embed_texts([c.text for c in all_chunks])
    assert store.upsert_chunks(all_chunks, vecs) == 6

    # Semantic search + filter by document_id and document_set_id
    q_vec = embedder.embed_query("Heterogeneous Graph Neural Network credit card fraud rings")
    hits = store.search_chunks(
        q_vec,
        document_id="fraud_gnn_2024",
        document_set_id=doc_set_id,
        limit=5,
    )
    assert len(hits) == 2
    assert all(h.payload["document_id"] == "fraud_gnn_2024" for h in hits)
    assert all(h.payload["document_set_id"] == doc_set_id for h in hits)

    # Update payload
    pid = deterministic_point_id(doc_set_id, "fraud_gnn_2024", "chunk", "fg_c1")
    store.update_payload(store.collections.chunks, pid, {"section": "Updated Intro"})
    filtered = store.filter_points(store.collections.chunks, document_id="fraud_gnn_2024")
    assert any(h.payload["section"] == "Updated Intro" for h in filtered)

    # Delete by document
    store.delete_by_document("fraud_gnn_2024")
    assert store.count_points(store.collections.chunks) == 4


def test_mock_mongodb_adapter_crud_operations():
    db = MockMongoDatabase("mock_fraud_db")
    doc_repo = DocumentRepository(db)  # type: ignore[arg-type]
    bundle_repo = KnowledgeBundleRepository(db)  # type: ignore[arg-type]

    doc_set_id, docs, exts = build_fraud_detection_dataset()
    bundle = KnowledgeBuilder().build_bundle(doc_set_id, docs, exts)

    for doc in docs:
        doc_repo.upsert(DocumentMetadataRecord.from_document(doc, status=ProcessingStatus.PROCESSING))
    assert len(doc_repo.list_by_document_set(doc_set_id)) == 3

    assert doc_repo.update_status("fraud_gnn_2024", ProcessingStatus.COMPLETED) is True
    updated = doc_repo.get_by_id("fraud_gnn_2024")
    assert updated is not None
    assert updated.status == ProcessingStatus.COMPLETED

    bundle_repo.upsert(KnowledgeBundleRecord.from_bundle(bundle))
    loaded_bundle = bundle_repo.get_by_document_set(doc_set_id)
    assert loaded_bundle is not None
    assert len(loaded_bundle.document_ids) == 3


def test_end_to_end_fraud_detection_mock_mode_without_credentials(monkeypatch, tmp_path: Path):
    """End-to-end test in MOCK_MODE=true with zero Gemini or DB credentials."""
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EVIDENCE_STORAGE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("GRAPH_STORAGE_DIR", str(tmp_path / "graphs"))

    service = build_service_from_env()
    assert isinstance(service.vector_store, MockQdrantVectorStore)
    assert isinstance(service.embedder, MockEmbedder)

    doc_set_id, docs, exts = build_fraud_detection_dataset()

    # 1. Store 3 fraud detection papers, chunks, structured knowledge, graph, and metadata
    store_res = service.store(
        StoreKnowledgeRequest(
            document_set_id=doc_set_id,
            documents=docs,
            extractions=exts,
            strict_evidence=True,
        )
    )
    assert len(store_res.document_ids) == 3
    assert store_res.chunks_indexed == 6
    assert store_res.entities_indexed == 10
    assert store_res.graph_nodes == 13  # 3 paper nodes + 10 entity nodes
    assert store_res.graph_edges == 13  # 10 MENTIONS + 3 typed relationships

    # 2. Semantic retrieval + original evidence + verified citations
    query_res = service.query(
        KnowledgeQueryRequest(
            question="How do GNNs detect organized credit card fraud rings and how fast are Transformers?",
            document_set_id=doc_set_id,
            top_k=5,
            graph_hops=1,
        )
    )
    assert query_res.grounded is True
    assert query_res.insufficient_evidence is False
    assert len(query_res.citations) >= 1

    # Verify every citation preserves document_id, chunk_id, page_number, and original_passage
    for cit in query_res.citations:
        assert cit.document_id in {"fraud_gnn_2024", "fraud_transformer_2025", "fraud_xai_2025"}
        assert cit.chunk_id
        assert cit.page_number >= 1
        assert len(cit.original_passage) > 0
        stored = service.evidence_store.get_by_chunk_id(cit.chunk_id)
        assert stored is not None
        assert stored.original_passage == cit.original_passage

    # 3. Verify React Flow graph export works offline with NetworkX
    rf_graph = service.get_graph(doc_set_id)
    assert rf_graph.metadata["node_count"] == 13
    assert rf_graph.metadata["edge_count"] == 13

