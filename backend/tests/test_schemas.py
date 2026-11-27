"""Tests for Pydantic schemas and document metadata models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.models.document import DocumentRecord
from backend.models.schemas import (
    ChunkSource,
    DocumentMetadata,
    ProcessedChunk,
    ProcessingStatus,
)


def test_processing_status_values() -> None:
    """Verify all required ProcessingStatus enum values exist."""
    assert [status.value for status in ProcessingStatus] == [
        "uploaded",
        "processing",
        "completed",
        "failed",
    ]


def test_document_metadata_schema_validation() -> None:
    """Verify DocumentMetadata validates and serializes all required fields."""
    metadata = DocumentMetadata(
        document_id="doc_001",
        file_name="paper.pdf",
        file_hash="abc123def456",
        file_size=2048,
        status=ProcessingStatus.COMPLETED,
        document_title="Research Paper Title",
        authors=["Alice Smith", "Bob Jones"],
        publication_year=2025,
        page_count=10,
        error_message=None,
    )

    dumped = metadata.model_dump()
    expected_keys = {
        "document_id",
        "file_name",
        "file_hash",
        "file_size",
        "status",
        "document_title",
        "authors",
        "publication_year",
        "page_count",
        "created_at",
        "updated_at",
        "error_message",
    }
    assert expected_keys.issubset(dumped.keys())
    assert dumped["status"] == "completed"

    record = DocumentRecord(**dumped)
    mongo_doc = record.to_mongo_doc()
    restored = DocumentRecord.from_mongo_doc({"_id": "mongo_obj_id", **mongo_doc})
    assert restored.document_id == "doc_001"
    assert restored.authors == ["Alice Smith", "Bob Jones"]


def test_processed_chunk_exact_contract() -> None:
    """Verify ProcessedChunk matches the exact agreed cross-team JSON contract."""
    payload = {
        "document_id": "doc_001",
        "chunk_id": "doc_001_chunk_001",
        "document_title": "Research Paper Title",
        "text": "Extracted document content...",
        "page_start": 3,
        "page_end": 4,
        "section": "Methodology",
        "source": {
            "file_name": "paper.pdf",
            "document_id": "doc_001",
        },
    }

    chunk = ProcessedChunk.model_validate(payload)
    assert chunk.model_dump() == payload


def test_processed_chunk_rejects_invalid_data() -> None:
    """Verify ProcessedChunk rejects extra fields, bad page ranges, and mismatched IDs."""
    with pytest.raises(ValidationError):
        ProcessedChunk(
            document_id="doc_001",
            chunk_id="doc_001_chunk_001",
            document_title="Research Paper Title",
            text="Some text",
            page_start=5,
            page_end=3,
            section="Methodology",
            source=ChunkSource(file_name="paper.pdf", document_id="doc_001"),
        )

    with pytest.raises(ValidationError):
        ProcessedChunk(
            document_id="doc_001",
            chunk_id="doc_001_chunk_001",
            document_title="Research Paper Title",
            text="Some text",
            page_start=1,
            page_end=2,
            section="Methodology",
            source=ChunkSource(file_name="paper.pdf", document_id="doc_999"),
        )

    with pytest.raises(ValidationError):
        ProcessedChunk.model_validate(
            {
                "document_id": "doc_001",
                "chunk_id": "doc_001_chunk_001",
                "document_title": "Research Paper Title",
                "text": "Some text",
                "page_start": 1,
                "page_end": 2,
                "section": "Methodology",
                "source": {"file_name": "paper.pdf", "document_id": "doc_001"},
                "unexpected_field": "not allowed",
            }
        )
