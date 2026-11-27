"""Tests for EvidenceStore preserving citation metadata and preventing fabrication."""

from __future__ import annotations

from pathlib import Path

from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput


def test_evidence_store_preserves_metadata_and_survives_restart(tmp_path: Path):
    doc = Document(
        document_id="doc_ev_1",
        document_set_id="set_ev",
        file_name="research_paper.pdf",
        title="Verifiable RAG Systems",
        authors=["Alice", "Bob"],
        year=2026,
        chunks=[
            DocumentChunk(
                document_id="doc_ev_1",
                document_set_id="set_ev",
                chunk_id="chunk_ev_1",
                text="Every citation must resolve to an exact stored source passage.",
                page_number=7,
                file_name="research_paper.pdf",
                section="4.2 Grounding",
            )
        ],
    )
    ext = Member2ExtractionOutput(
        document_id="doc_ev_1",
        findings=[{"name": "Exact Citation Grounding", "evidence_references": ["chunk_ev_1"]}],
    )
    bundle = KnowledgeBuilder().build_bundle("set_ev", [doc], [ext])

    store = EvidenceStore(storage_dir=tmp_path / "evidence")
    ingested = store.ingest_bundle(bundle)
    assert ingested == 1

    # Simulate restart
    reloaded = EvidenceStore(storage_dir=tmp_path / "evidence")
    rec = reloaded.get_by_chunk_id("chunk_ev_1")
    assert rec is not None
    assert rec.document_id == "doc_ev_1"
    assert rec.document_title == "Verifiable RAG Systems"
    assert rec.document_set_id == "set_ev"
    assert rec.chunk_id == "chunk_ev_1"
    assert rec.file_name == "research_paper.pdf"
    assert rec.page_number == 7
    assert rec.section == "4.2 Grounding"
    assert "exact stored source passage" in rec.original_passage
    assert rec.citation_metadata["authors"] == ["Alice", "Bob"]
    assert rec.citation_metadata["year"] == 2026

    # Lookup by evidence_id from bundle entity
    ev_id = bundle.findings[0].evidence_references[0].evidence_id
    by_ev = reloaded.get_by_evidence_id(ev_id)
    assert by_ev is not None
    assert by_ev.chunk_id == "chunk_ev_1"

    # Never fabricate evidence
    assert reloaded.get_by_chunk_id("non_existent_chunk") is None
    assert reloaded.get_by_evidence_id("non_existent_ev") is None
    assert reloaded.verify_passage("chunk_ev_1", "exact stored source passage") is True
    assert reloaded.verify_passage("chunk_ev_1", "fabricated claim") is False

