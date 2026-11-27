"""Tests for MongoDB models and repositories using mongomock."""

from __future__ import annotations

import mongomock

from knowledge.mongo.models import (
    DocumentMetadataRecord,
    GraphSnapshotRecord,
    KnowledgeBundleRecord,
    ProcessingStatus,
    ProcessingStatusRecord,
)
from knowledge.mongo.repositories import (
    DocumentRepository,
    GraphSnapshotRepository,
    KnowledgeBundleRepository,
    ProcessingStatusRepository,
)
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput


def test_mongo_repositories_crud_and_idempotency():
    db = mongomock.MongoClient()["test_knowledge_rag"]
    doc_repo = DocumentRepository(db)
    bundle_repo = KnowledgeBundleRepository(db)
    status_repo = ProcessingStatusRepository(db)
    graph_repo = GraphSnapshotRepository(db)

    doc = Document(
        document_id="doc_1",
        document_set_id="set_1",
        file_name="paper.pdf",
        title="Test Paper",
        total_pages=4,
        chunks=[
            DocumentChunk(
                document_id="doc_1",
                document_set_id="set_1",
                chunk_id="c1",
                text="Sample chunk text.",
                page_number=1,
                file_name="paper.pdf",
            )
        ],
    )
    ext = Member2ExtractionOutput(
        document_id="doc_1",
        concepts=[{"name": "Test Concept", "evidence_references": ["c1"]}],
    )
    bundle = KnowledgeBuilder().build_bundle("set_1", [doc], [ext])

    # DocumentMetadataRecord upsert & status update
    doc_record = DocumentMetadataRecord.from_document(doc, status=ProcessingStatus.PROCESSING)
    doc_repo.upsert(doc_record)
    doc_repo.upsert(doc_record)
    assert len(doc_repo.list_by_document_set("set_1")) == 1
    assert doc_repo.update_status("doc_1", ProcessingStatus.COMPLETED) is True
    loaded_doc = doc_repo.get_by_id("doc_1")
    assert loaded_doc is not None
    assert loaded_doc.status == ProcessingStatus.COMPLETED
    assert loaded_doc.chunk_count == 1

    # KnowledgeBundleRecord upsert
    bundle_record = KnowledgeBundleRecord.from_bundle(bundle)
    bundle_repo.upsert(bundle_record)
    loaded_bundle = bundle_repo.get_by_document_set("set_1")
    assert loaded_bundle is not None
    assert loaded_bundle.entity_counts["concepts"] == 1
    assert bundle_repo.update_status(bundle_record.bundle_id, ProcessingStatus.COMPLETED) is True

    # ProcessingStatusRecord
    status_repo.upsert(
        ProcessingStatusRecord(
            job_id="job_1",
            document_set_id="set_1",
            document_id="doc_1",
            stage="qdrant_upsert",
            status=ProcessingStatus.COMPLETED,
            details={"chunks_upserted": 1},
        )
    )
    job = status_repo.get_by_job_id("job_1")
    assert job is not None
    assert job.stage == "qdrant_upsert"
    assert len(status_repo.list_by_document_set("set_1")) == 1

    # GraphSnapshotRecord
    graph_repo.save_snapshot(
        GraphSnapshotRecord(
            snapshot_id="snap_1",
            document_set_id="set_1",
            storage_path="./data/graphs/set_1.json",
            node_count=10,
            edge_count=12,
        )
    )
    latest = graph_repo.get_latest_for_document_set("set_1")
    assert latest is not None
    assert latest.node_count == 10
    assert len(graph_repo.list_for_document_set("set_1")) == 1

