"""Validation tests for Step 1 OKF schemas, KnowledgeBuilder, and OKFValidator."""

from __future__ import annotations

from pathlib import Path

import pytest

from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import (
    Concept,
    Document,
    DocumentChunk,
    EvidenceReference,
    Finding,
    KnowledgeRelationship,
    Limitation,
    Member2ExtractionOutput,
    Methodology,
    Objective,
    ResearchGap,
    ResearchProblem,
    UnifiedKnowledgeBundle,
)
from knowledge.okf.validator import OKFValidator


def _make_sample_documents() -> list[Document]:
    return [
        Document(
            document_id="doc_1",
            document_set_id="set_multi",
            file_name="paper_one.pdf",
            title="Paper One on Grounded RAG",
            authors=["A. Author"],
            year=2025,
            total_pages=8,
            chunks=[
                DocumentChunk(
                    document_id="doc_1",
                    document_set_id="set_multi",
                    chunk_id="doc1_c1",
                    text="Vector-only retrieval lacks explicit relational reasoning.",
                    page_number=1,
                    file_name="paper_one.pdf",
                    section="Introduction",
                )
            ],
        ),
        Document(
            document_id="doc_2",
            document_set_id="set_multi",
            file_name="paper_two.pdf",
            title="Paper Two on Knowledge Graphs",
            authors=["B. Author"],
            year=2026,
            total_pages=10,
            chunks=[
                DocumentChunk(
                    document_id="doc_2",
                    document_set_id="set_multi",
                    chunk_id="doc2_c1",
                    text="Structured knowledge graphs enable multi-hop evidence synthesis.",
                    page_number=3,
                    file_name="paper_two.pdf",
                    section="Methods",
                )
            ],
        ),
    ]


def _make_sample_extractions() -> list[Member2ExtractionOutput]:
    return [
        Member2ExtractionOutput(
            document_id="doc_1",
            concepts=[
                {
                    "name": "Vector Retrieval",
                    "description": "Dense similarity search over document chunks.",
                    "evidence_references": ["doc1_c1"],
                }
            ],
            research_problems=[
                {
                    "name": "Relational Reasoning Deficit",
                    "description": "Flat chunks miss multi-hop structure.",
                    "evidence_references": ["doc1_c1"],
                }
            ],
            limitations=[
                {
                    "name": "No Explicit Graph Edges",
                    "description": "Vector stores do not model typed relationships.",
                    "evidence_references": ["doc1_c1"],
                }
            ],
            relationships=[
                {
                    "source": "Vector Retrieval",
                    "target": "Relational Reasoning Deficit",
                    "relationship_type": "EXHIBITS",
                    "evidence_references": ["doc1_c1"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="doc_2",
            objectives=[
                {
                    "name": "Multi-hop Synthesis",
                    "description": "Connect evidence across papers.",
                    "evidence_references": ["doc2_c1"],
                }
            ],
            methodologies=[
                {
                    "name": "Knowledge Graph Traversal",
                    "description": "Traverse typed entity relationships.",
                    "evidence_references": ["doc2_c1"],
                }
            ],
            findings=[
                {
                    "name": "Improved Provenance",
                    "description": "Graph links preserve source passages.",
                    "evidence_references": ["doc2_c1"],
                }
            ],
            research_gaps=[
                {
                    "name": "Cross-Paper Alignment",
                    "description": "Aligning entities across heterogeneous PDFs.",
                    "evidence_references": ["doc2_c1"],
                }
            ],
            relationships=[
                {
                    "source": "Knowledge Graph Traversal",
                    "target": "Multi-hop Synthesis",
                    "relationship_type": "ENABLES",
                    "evidence_references": ["doc2_c1"],
                }
            ],
        ),
    ]


def test_build_multi_paper_bundle_and_deterministic_ids():
    builder = KnowledgeBuilder()
    docs = _make_sample_documents()
    exts = _make_sample_extractions()

    bundle_a = builder.build_bundle("set_multi", docs, exts)
    bundle_b = builder.build_bundle("set_multi", docs, exts)

    assert len(bundle_a.documents) == 2
    assert len(bundle_a.concepts) == 1
    assert len(bundle_a.research_problems) == 1
    assert len(bundle_a.objectives) == 1
    assert len(bundle_a.methodologies) == 1
    assert len(bundle_a.findings) == 1
    assert len(bundle_a.limitations) == 1
    assert len(bundle_a.research_gaps) == 1
    assert len(bundle_a.relationships) == 2

    # Stable IDs across rebuilds
    assert [e.id for e in bundle_a.all_entities()] == [e.id for e in bundle_b.all_entities()]
    assert [r.id for r in bundle_a.relationships] == [r.id for r in bundle_b.relationships]

    # Every evidence reference preserves document_id, chunk_id, page_number, original_passage
    for entity in bundle_a.all_entities():
        assert len(entity.evidence_references) == 1
        ev = entity.evidence_references[0]
        assert ev.document_id == entity.document_id
        assert ev.chunk_id
        assert ev.page_number >= 1
        assert len(ev.original_passage) > 0


def test_json_roundtrip_and_example_bundle_validation():
    builder = KnowledgeBuilder()
    bundle = builder.build_bundle("set_multi", _make_sample_documents(), _make_sample_extractions())

    json_str = bundle.model_dump_json()
    reloaded = UnifiedKnowledgeBundle.model_validate_json(json_str)
    assert reloaded.document_set_id == "set_multi"
    assert OKFValidator().validate(reloaded, strict_evidence=True).is_valid is True

    # Validate examples/sample_knowledge_bundle.json
    example_path = Path(__file__).resolve().parent.parent / "examples" / "sample_knowledge_bundle.json"
    example_bundle = UnifiedKnowledgeBundle.model_validate_json(
        example_path.read_text(encoding="utf-8")
    )
    result = OKFValidator().validate(example_bundle, strict_evidence=True)
    assert result.is_valid is True, f"Example bundle errors: {result.errors}"
    assert len(example_bundle.documents) == 2


def test_validator_rejects_dangling_references_and_missing_strict_evidence():
    docs = _make_sample_documents()
    bad_ext = [
        Member2ExtractionOutput(
            document_id="doc_1",
            concepts=[{"name": "Orphan Concept"}],
            relationships=[
                {
                    "source": "Orphan Concept",
                    "target": "NonExistentTarget",
                    "relationship_type": "RELATES_TO",
                    "evidence_references": ["missing_chunk"],
                }
            ],
        )
    ]
    bundle = KnowledgeBuilder().build_bundle("set_multi", docs, bad_ext)

    # Strict evidence fails because Orphan Concept has no evidence_references,
    # and relationship target NonExistentTarget does not exist.
    result = OKFValidator().validate(bundle, strict_evidence=True)
    assert result.is_valid is False
    assert any("no evidence_references" in err for err in result.errors)
    assert any("NonExistentTarget" in err for err in result.errors)


def test_evidence_reference_requires_non_empty_passage():
    with pytest.raises(ValueError):
        EvidenceReference(
            evidence_id="ev_1",
            document_id="doc_1",
            chunk_id="chunk_1",
            page_number=1,
            original_passage="   ",
        )


def test_all_twelve_models_importable_and_instantiable():
    ev = EvidenceReference(
        evidence_id="ev_1",
        document_id="d1",
        chunk_id="c1",
        page_number=1,
        original_passage="Sample passage.",
    )
    chunk = DocumentChunk(
        document_id="d1",
        document_set_id="s1",
        chunk_id="c1",
        text="Sample passage.",
        page_number=1,
        file_name="paper.pdf",
    )
    doc = Document(document_id="d1", document_set_id="s1", file_name="paper.pdf", chunks=[chunk])
    c = Concept(id="c_1", document_id="d1", name="C", evidence_references=[ev])
    p = ResearchProblem(id="p_1", document_id="d1", name="P", evidence_references=[ev])
    o = Objective(id="o_1", document_id="d1", name="O", evidence_references=[ev])
    m = Methodology(id="m_1", document_id="d1", name="M", evidence_references=[ev])
    f = Finding(id="f_1", document_id="d1", name="F", evidence_references=[ev])
    lim = Limitation(id="l_1", document_id="d1", name="L", evidence_references=[ev])
    g = ResearchGap(id="g_1", document_id="d1", name="G", evidence_references=[ev])
    rel = KnowledgeRelationship(
        id="r_1",
        source_id="c_1",
        target_id="p_1",
        relationship_type="ADDRESSES",
        evidence_references=[ev],
    )
    bundle = UnifiedKnowledgeBundle(
        document_set_id="s1",
        documents=[doc],
        concepts=[c],
        research_problems=[p],
        objectives=[o],
        methodologies=[m],
        findings=[f],
        limitations=[lim],
        research_gaps=[g],
        relationships=[rel],
    )
    assert OKFValidator().validate(bundle, strict_evidence=True).is_valid is True
