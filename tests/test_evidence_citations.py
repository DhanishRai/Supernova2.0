"""Step 3 Testing: Evidence Store and Citation Builder validation suite."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from api.routes import KnowledgeRAGService
from api.schemas import KnowledgeQueryRequest, StoreKnowledgeRequest
from examples.fraud_detection_mock_dataset import build_fraud_detection_dataset
from knowledge.evidence.evidence_store import EvidenceStore, StoredEvidenceRecord
from knowledge.graph.graph_store import GraphStore
from knowledge.mongo.mock_db import MockMongoDatabase
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import DocumentChunk
from knowledge.qdrant import MockQdrantVectorStore
from rag.citation_builder import CitationBuilder, GroundedAnswerGenerator
from rag.context_builder import BuiltContext, ContextBuilder, EvidenceSlot
from rag.embeddings import MockEmbedder
from rag.retrieval import RetrievalResult, RetrievedEvidenceChunk


def test_1_evidence_insertion(tmp_path: Path):
    """Insert evidence from 3 papers and verify all required fields are preserved."""
    doc_set_id, documents, extractions = build_fraud_detection_dataset()
    bundle = KnowledgeBuilder().build_bundle(doc_set_id, documents, extractions)

    store = EvidenceStore(storage_dir=tmp_path / "evidence")
    inserted_count = store.ingest_bundle(bundle)
    assert inserted_count == 6

    for doc in documents:
        for chunk in doc.chunks:
            rec = store.get_by_chunk_id(chunk.chunk_id)
            assert rec is not None
            assert rec.document_id == doc.document_id
            assert rec.document_title == doc.title
            assert rec.document_set_id == doc.document_set_id
            assert rec.chunk_id == chunk.chunk_id
            assert rec.page_number == chunk.page_number
            assert rec.original_passage == chunk.text
            assert rec.section == chunk.section


def test_2_evidence_retrieval(tmp_path: Path):
    """Retrieve evidence by document_id, chunk_id, and document_set_id with exact passage match."""
    doc_set_id, documents, _ = build_fraud_detection_dataset()
    store = EvidenceStore(storage_dir=tmp_path / "evidence")
    store.ingest_documents(documents)

    # By document_id
    doc_records = store.get_for_document("fraud_transformer_2025")
    assert len(doc_records) == 2
    assert [r.chunk_id for r in doc_records] == ["ft_c1", "ft_c2"]

    # By chunk_id
    chunk_rec = store.get_by_chunk_id("fg_c2")
    assert chunk_rec is not None
    expected_text = documents[0].chunks[1].text
    assert chunk_rec.original_passage == expected_text

    # By document_set_id
    set_records = store.get_for_document_set(doc_set_id)
    assert len(set_records) == 6
    assert {r.document_id for r in set_records} == {
        "fraud_gnn_2024",
        "fraud_transformer_2025",
        "fraud_xai_2025",
    }


def test_3_citation_generation(tmp_path: Path):
    """Generate citations from retrieved evidence and verify all citation fields."""
    _, documents, _ = build_fraud_detection_dataset()
    store = EvidenceStore(storage_dir=tmp_path / "evidence")
    store.ingest_documents(documents)

    rec = store.get_by_chunk_id("fx_c2")
    assert rec is not None

    retrieval_res = RetrievalResult(
        chunks=[RetrievedEvidenceChunk(evidence=rec, score=0.92, matched_via="chunk_vector")]
    )
    built = ContextBuilder().build(retrieval_res)
    cit_res = CitationBuilder(store).build_citations(
        answer_text="SHAP explanations reduce false-positive review time by 34% [E1].",
        built_context=built,
    )

    assert len(cit_res.citations) == 1
    assert cit_res.rejected_markers == []
    cit = cit_res.citations[0]
    assert cit.document_title == "Explainable AI and Cost-Sensitive Learning for Imbalanced Financial Fraud"
    assert cit.page_number == 12
    assert cit.document_id == "fraud_xai_2025"
    assert cit.chunk_id == "fx_c2"
    assert cit.original_passage == rec.original_passage


def test_4_invalid_citations(tmp_path: Path):
    """Reject nonexistent chunk IDs, invalid page references, and unstored evidence."""
    # Invalid page_number (< 1) is rejected by schema validation
    with pytest.raises(ValidationError):
        StoredEvidenceRecord(
            document_id="doc_1",
            document_set_id="set_1",
            chunk_id="bad_page_chunk",
            file_name="paper.pdf",
            page_number=0,
            original_passage="Some text.",
        )

    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id="doc_1",
            document_set_id="set_1",
            chunk_id="bad_page_chunk",
            text="Some text.",
            page_number=-2,
            file_name="paper.pdf",
        )

    # Empty EvidenceStore: even if a slot exists in context, unstored chunk is rejected
    empty_store = EvidenceStore(storage_dir=tmp_path / "empty_evidence")
    fake_record = StoredEvidenceRecord(
        document_id="doc_ghost",
        document_set_id="set_ghost",
        chunk_id="nonexistent_chunk_999",
        file_name="ghost.pdf",
        page_number=1,
        original_passage="Ghost passage.",
    )
    built = BuiltContext(
        prompt_context="[E1] Ghost passage.",
        slots={
            "E1": EvidenceSlot(
                marker="E1",
                evidence=fake_record,
                score=0.9,
                matched_via="chunk_vector",
            )
        },
        has_evidence=True,
    )
    cit_res = CitationBuilder(empty_store).build_citations(
        answer_text="Unsupported claim [E1] and fabricated marker [E42].",
        built_context=built,
    )
    assert cit_res.citations == []
    assert cit_res.rejected_markers == ["E1", "E42"]


def test_5_multiple_document_citations(tmp_path: Path):
    """Verify multi-paper citations map to exact documents/pages and deduplicate repeats."""
    _, documents, _ = build_fraud_detection_dataset()
    store = EvidenceStore(storage_dir=tmp_path / "evidence")
    store.ingest_documents(documents)

    r1 = store.get_by_chunk_id("fg_c1")
    r2 = store.get_by_chunk_id("ft_c2")
    r3 = store.get_by_chunk_id("fx_c1")
    assert r1 is not None and r2 is not None and r3 is not None

    retrieval_res = RetrievalResult(
        chunks=[
            RetrievedEvidenceChunk(evidence=r1, score=0.95, matched_via="chunk_vector"),
            RetrievedEvidenceChunk(evidence=r2, score=0.90, matched_via="chunk_vector"),
            RetrievedEvidenceChunk(evidence=r3, score=0.85, matched_via="chunk_vector"),
        ]
    )
    built = ContextBuilder().build(retrieval_res)

    # Answer cites [E1] twice, plus [E2] and [E3]
    answer = "Fraud rings share devices [E1]. Latency is 14ms [E2]. Class imbalance is severe [E3]. Repeat [E1]."
    cit_res = CitationBuilder(store).build_citations(answer, built)

    assert len(cit_res.citations) == 3
    assert [c.marker for c in cit_res.citations] == ["E1", "E2", "E3"]

    by_doc = {c.document_id: c.page_number for c in cit_res.citations}
    assert by_doc == {
        "fraud_gnn_2024": 2,
        "fraud_transformer_2025": 7,
        "fraud_xai_2025": 3,
    }


def test_6_end_to_end_grounding(tmp_path: Path):
    """End-to-end question -> retrieval -> citations -> EvidenceStore verification."""
    doc_set_id, documents, extractions = build_fraud_detection_dataset()
    service = KnowledgeRAGService(
        vector_store=MockQdrantVectorStore(vector_size=768),
        evidence_store=EvidenceStore(storage_dir=tmp_path / "evidence"),
        graph_store=GraphStore(storage_dir=tmp_path / "graphs"),
        mongo_db=MockMongoDatabase("grounding_test_db"),
        embedder=MockEmbedder(dimension=768),
        answer_generator=GroundedAnswerGenerator(mock_mode=True),
    )

    service.store(
        StoreKnowledgeRequest(
            document_set_id=doc_set_id,
            documents=documents,
            extractions=extractions,
            strict_evidence=True,
        )
    )

    resp = service.query(
        KnowledgeQueryRequest(
            question="How do Heterogeneous Graph Neural Networks and Temporal Attention detect fraud?",
            document_set_id=doc_set_id,
            top_k=5,
            graph_hops=1,
        )
    )

    assert resp.grounded is True
    assert resp.insufficient_evidence is False
    assert len(resp.citations) >= 1

    for cit in resp.citations:
        stored = service.evidence_store.get_by_chunk_id(cit.chunk_id)
        assert stored is not None
        assert stored.document_id == cit.document_id
        assert stored.page_number == cit.page_number
        assert service.evidence_store.verify_passage(cit.chunk_id, cit.original_passage) is True

