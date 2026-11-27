"""Tests for Step 4 RAG retrieval, graph retrieval, context building, and citation verification."""

from __future__ import annotations

from pathlib import Path

import mongomock

from api.routes import KnowledgeRAGService
from api.schemas import KnowledgeQueryRequest, StoreKnowledgeRequest
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import QdrantVectorStore
from rag.citation_builder import CitationBuilder, GroundedAnswerGenerator
from rag.embeddings import MockEmbedder


def _make_service(tmp_path: Path) -> KnowledgeRAGService:
    embedder = MockEmbedder(dimension=768)
    qdrant = get_qdrant_client(in_memory=True)
    vector_store = QdrantVectorStore(client=qdrant, vector_size=768)
    evidence_store = EvidenceStore(storage_dir=tmp_path / "evidence")
    graph_store = GraphStore(storage_dir=tmp_path / "graphs")
    mongo_db = mongomock.MongoClient()["test_rag_db"]
    return KnowledgeRAGService(
        vector_store=vector_store,
        evidence_store=evidence_store,
        graph_store=graph_store,
        mongo_db=mongo_db,
        embedder=embedder,
        answer_generator=GroundedAnswerGenerator(mock_mode=True),
    )


def _seed_two_sets(service: KnowledgeRAGService) -> None:
    service.store(
        StoreKnowledgeRequest(
            document_set_id="set_alpha",
            documents=[
                Document(
                    document_id="doc_alpha_1",
                    document_set_id="set_alpha",
                    file_name="alpha.pdf",
                    title="Alpha Graph RAG",
                    chunks=[
                        DocumentChunk(
                            document_id="doc_alpha_1",
                            document_set_id="set_alpha",
                            chunk_id="alpha_c1",
                            text="Graph RAG reduces hallucinations by linking claims to verified passages.",
                            page_number=2,
                            file_name="alpha.pdf",
                            section="Methods",
                        )
                    ],
                )
            ],
            extractions=[
                Member2ExtractionOutput(
                    document_id="doc_alpha_1",
                    concepts=[{"name": "Graph RAG", "evidence_references": ["alpha_c1"]}],
                    findings=[{"name": "Reduced Hallucinations", "evidence_references": ["alpha_c1"]}],
                    relationships=[
                        {
                            "source": "Graph RAG",
                            "target": "Reduced Hallucinations",
                            "relationship_type": "PRODUCES",
                            "evidence_references": ["alpha_c1"],
                        }
                    ],
                )
            ],
        )
    )
    service.store(
        StoreKnowledgeRequest(
            document_set_id="set_beta",
            documents=[
                Document(
                    document_id="doc_beta_1",
                    document_set_id="set_beta",
                    file_name="beta.pdf",
                    title="Beta Quantum Study",
                    chunks=[
                        DocumentChunk(
                            document_id="doc_beta_1",
                            document_set_id="set_beta",
                            chunk_id="beta_c1",
                            text="Quantum annealing optimizes combinatorial scheduling problems.",
                            page_number=4,
                            file_name="beta.pdf",
                            section="Results",
                        )
                    ],
                )
            ],
            extractions=[
                Member2ExtractionOutput(
                    document_id="doc_beta_1",
                    concepts=[{"name": "Quantum Annealing", "evidence_references": ["beta_c1"]}],
                )
            ],
        )
    )


def test_rag_workflow_filters_by_document_set_and_verifies_citations(tmp_path: Path):
    service = _make_service(tmp_path)
    _seed_two_sets(service)

    resp = service.query(
        KnowledgeQueryRequest(
            question="How does Graph RAG reduce hallucinations?",
            document_set_id="set_alpha",
            top_k=4,
            graph_hops=1,
        )
    )
    assert resp.grounded is True
    assert resp.insufficient_evidence is False
    assert len(resp.citations) >= 1
    assert all(c.document_set_id == "set_alpha" for c in resp.citations)
    assert resp.graph_context is not None
    assert any(n.label == "Graph RAG" for n in resp.graph_context.nodes)


def test_citation_builder_rejects_fabricated_citations(tmp_path: Path):
    service = _make_service(tmp_path)
    _seed_two_sets(service)

    retrieval = service.semantic_retriever.retrieve(
        question="Graph RAG hallucinations",
        document_set_id="set_alpha",
        top_k=2,
    )
    built = service.context_builder.build(retrieval)

    fake_answer = "Graph RAG helps [E1], and Mars has water [E99]."
    result = CitationBuilder(service.evidence_store).build_citations(fake_answer, built)

    assert [c.marker for c in result.citations] == ["E1"]
    assert result.rejected_markers == ["E99"]


def test_insufficient_evidence_when_no_matching_documents(tmp_path: Path):
    service = _make_service(tmp_path)
    resp = service.query(
        KnowledgeQueryRequest(
            question="What is the boiling point of liquid nitrogen?",
            document_set_id="non_existent_set",
        )
    )
    assert resp.grounded is False
    assert resp.insufficient_evidence is True
    assert resp.citations == []
    assert "insufficient evidence" in resp.answer.lower()

