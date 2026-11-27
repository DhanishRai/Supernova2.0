"""Step 4 Testing: Complete RAG Retrieval Pipeline validation suite."""

from __future__ import annotations

from pathlib import Path

from backend.api.knowledge_routes import KnowledgeRAGService
from backend.api.knowledge_schemas import KnowledgeQueryRequest, KnowledgeRetrieveRequest, StoreKnowledgeRequest
from tests.fixtures.fraud_detection_mock_dataset import build_fraud_detection_dataset
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.mongo.mock_db import MockMongoDatabase
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput
from knowledge.qdrant import MockQdrantVectorStore
from rag.citation_builder import GroundedAnswerGenerator
from rag.context_builder import ContextBuilder
from rag.embeddings import MockEmbedder
from rag.retrieval import RetrievalResult


def _build_mock_service(tmp_path: Path) -> KnowledgeRAGService:
    return KnowledgeRAGService(
        vector_store=MockQdrantVectorStore(vector_size=768),
        evidence_store=EvidenceStore(storage_dir=tmp_path / "evidence"),
        graph_store=GraphStore(storage_dir=tmp_path / "graphs"),
        mongo_db=MockMongoDatabase("rag_pipeline_test_db"),
        embedder=MockEmbedder(dimension=768),
        answer_generator=GroundedAnswerGenerator(mock_mode=True),
    )


def _seed_fraud_and_unrelated(service: KnowledgeRAGService) -> str:
    doc_set_id, docs, exts = build_fraud_detection_dataset()
    service.store(
        StoreKnowledgeRequest(
            document_set_id=doc_set_id,
            documents=docs,
            extractions=exts,
            strict_evidence=True,
        )
    )

    # Seed an unrelated paper in a different document_set_id to test isolation
    service.store(
        StoreKnowledgeRequest(
            document_set_id="set_astrophysics_2026",
            documents=[
                Document(
                    document_id="astro_exoplanet_2026",
                    document_set_id="set_astrophysics_2026",
                    file_name="exoplanets.pdf",
                    title="Exoplanet Transit Spectroscopy",
                    chunks=[
                        DocumentChunk(
                            document_id="astro_exoplanet_2026",
                            document_set_id="set_astrophysics_2026",
                            chunk_id="astro_c1",
                            text="JWST transmission spectra detect methane in hot Jupiter atmospheres.",
                            page_number=4,
                            file_name="exoplanets.pdf",
                            section="Observations",
                        )
                    ],
                )
            ],
            extractions=[
                Member2ExtractionOutput(
                    document_id="astro_exoplanet_2026",
                    concepts=[{"name": "Transit Spectroscopy", "evidence_references": ["astro_c1"]}],
                )
            ],
            strict_evidence=True,
        )
    )
    return doc_set_id


def test_1_semantic_retrieval(tmp_path: Path):
    """Insert 3 papers with multiple chunks and retrieve relevant passages via natural language."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    res = service.semantic_retriever.retrieve(
        question="How do Heterogeneous Graph Neural Networks detect credit card fraud rings?",
        document_set_id=doc_set_id,
        top_k=4,
    )
    assert len(res.chunks) >= 2
    assert any(c.evidence.document_id == "fraud_gnn_2024" for c in res.chunks)
    assert any("Heterogeneous Graph Neural Network" in c.evidence.original_passage for c in res.chunks)


def test_2_metadata_filtering(tmp_path: Path):
    """Filter by document_set_id and document_id, excluding unrelated papers."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    set_res = service.semantic_retriever.retrieve(
        question="fraud detection neural network",
        document_set_id=doc_set_id,
        top_k=10,
    )
    assert len(set_res.chunks) >= 1
    assert all(c.evidence.document_set_id == doc_set_id for c in set_res.chunks)
    assert all(c.evidence.document_id != "astro_exoplanet_2026" for c in set_res.chunks)

    doc_res = service.semantic_retriever.retrieve(
        question="fraud latency attention",
        document_set_id=doc_set_id,
        document_id="fraud_transformer_2025",
        top_k=10,
    )
    assert len(doc_res.chunks) == 2
    assert all(c.evidence.document_id == "fraud_transformer_2025" for c in doc_res.chunks)


def test_3_graph_assisted_retrieval(tmp_path: Path):
    """Retrieve related concepts, findings, connected papers, relationships, and evidence."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    sem_res = service.semantic_retriever.retrieve(
        question="Heterogeneous Graph Neural Network fraud rings",
        document_set_id=doc_set_id,
        top_k=3,
    )
    graph_ctx = service.graph_retriever.retrieve(
        question="Heterogeneous Graph Neural Network",
        document_set_id=doc_set_id,
        seed_entity_ids=sem_res.seed_entity_ids,
        hops=1,
    )

    node_types = {n.node_type for n in graph_ctx.nodes}
    assert "paper" in node_types
    assert "concept" in node_types
    assert any(e.relationship_type in {"DETECTS", "MENTIONS"} for e in graph_ctx.edges)
    assert len(graph_ctx.evidence_chunks) >= 1


def test_4_structured_knowledge_retrieval(tmp_path: Path):
    """Retrieve findings, methodologies, limitations, and research gaps."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    ret = service.retrieve(
        KnowledgeRetrieveRequest(
            question=(
                "14ms latency Quantized Temporal Attention Focal Loss with SHAP "
                "Severe Class Imbalance Adversarial Concept Drift"
            ),
            document_set_id=doc_set_id,
            top_k=10,
        )
    )
    entity_types = {sk.entity_type for sk in ret.structured_knowledge}
    assert {"finding", "methodology", "limitation", "research_gap"} <= entity_types


def test_5_context_construction(tmp_path: Path):
    """Combine passages & structured knowledge, deduplicate evidence, and avoid fabrication."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    sem_res = service.semantic_retriever.retrieve(
        question="Quantized Temporal Attention 14ms latency",
        document_set_id=doc_set_id,
        top_k=4,
    )
    graph_ctx = service.graph_retriever.retrieve(
        question="Quantized Temporal Attention",
        document_set_id=doc_set_id,
        seed_entity_ids=sem_res.seed_entity_ids,
        hops=1,
    )

    # Deliberately pass duplicated chunk entries to verify deduplication
    duplicated_retrieval = RetrievalResult(
        chunks=[*sem_res.chunks, *sem_res.chunks],
        structured_knowledge=sem_res.structured_knowledge,
        seed_entity_ids=sem_res.seed_entity_ids,
    )
    built = ContextBuilder().build(duplicated_retrieval, graph_ctx)

    assert built.has_evidence is True
    assert "STRUCTURED KNOWLEDGE" in built.prompt_context
    assert "ORIGINAL SOURCE EVIDENCE" in built.prompt_context

    slot_chunk_ids = [slot.evidence.chunk_id for slot in built.slots.values()]
    assert len(slot_chunk_ids) == len(set(slot_chunk_ids))

    for slot in built.slots.values():
        stored = service.evidence_store.get_by_chunk_id(slot.evidence.chunk_id)
        assert stored is not None
        assert stored.original_passage == slot.evidence.original_passage


def test_6_citation_integrity(tmp_path: Path):
    """Verify citations come only from retrieved evidence with exact page, doc, and chunk IDs."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    resp = service.query(
        KnowledgeQueryRequest(
            question="How does SHAP reduce false-positive analyst review time?",
            document_set_id=doc_set_id,
            top_k=4,
        )
    )
    assert resp.grounded is True
    assert len(resp.citations) >= 1

    for cit in resp.citations:
        stored = service.evidence_store.get_by_chunk_id(cit.chunk_id)
        assert stored is not None
        assert cit.document_id == stored.document_id
        assert cit.page_number == stored.page_number
        assert cit.original_passage == stored.original_passage


def test_7_insufficient_evidence(tmp_path: Path):
    """Unrelated question returns insufficient-evidence without inventing an answer."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    # Unrelated topic with positive similarity threshold -> zero matching evidence
    resp = service.query(
        KnowledgeQueryRequest(
            question="What is the chemical synthesis of penicillin?",
            document_set_id=doc_set_id,
            score_threshold=0.05,
        )
    )
    assert resp.grounded is False
    assert resp.insufficient_evidence is True
    assert resp.citations == []
    assert "insufficient evidence" in resp.answer.lower()


def test_8_multi_document_synthesis_support(tmp_path: Path):
    """Question spanning two papers retrieves evidence from both with preserved references."""
    service = _build_mock_service(tmp_path)
    doc_set_id = _seed_fraud_and_unrelated(service)

    resp = service.query(
        KnowledgeQueryRequest(
            question=(
                "How do Heterogeneous Graph Neural Networks detect fraud rings and "
                "how does Quantized Temporal Attention achieve 14ms latency?"
            ),
            document_set_id=doc_set_id,
            top_k=6,
            graph_hops=1,
        )
    )
    assert resp.grounded is True
    retrieved_docs = {c.evidence.document_id for c in resp.retrieved_chunks}
    assert {"fraud_gnn_2024", "fraud_transformer_2025"} <= retrieved_docs

    cited_docs = {c.document_id for c in resp.citations}
    assert len(cited_docs) >= 2
