"""Reusable Pydantic schemas for API responses, document metadata, and chunks."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProcessingStatus(str, Enum):
    """Lifecycle states for an uploaded document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentMetadata(BaseModel):
    """Metadata describing an uploaded document and its processing state."""

    model_config = ConfigDict(use_enum_values=True)

    document_id: str = Field(..., min_length=1, description="Unique document identifier")
    file_name: str = Field(..., min_length=1, description="Original uploaded file name")
    stored_file_path: str | None = Field(
        default=None, description="Relative or absolute path to stored PDF on disk"
    )
    file_hash: str = Field(..., min_length=1, description="SHA-256 hash of the file")
    file_size: int = Field(..., ge=0, description="File size in bytes")
    status: ProcessingStatus = Field(
        default=ProcessingStatus.UPLOADED,
        description="Current document processing status",
    )
    document_title: str | None = Field(
        default=None, description="Extracted or inferred document title"
    )
    authors: list[str] = Field(
        default_factory=list, description="Extracted document authors"
    )
    publication_year: int | None = Field(
        default=None, ge=1000, le=2100, description="Extracted publication year"
    )
    page_count: int | None = Field(
        default=None, ge=0, description="Total number of pages in the document"
    )
    chunk_count: int | None = Field(
        default=None, ge=0, description="Number of processed chunks generated"
    )
    progress: int | None = Field(
        default=None, ge=0, le=100, description="Processing progress percentage (0-100)"
    )
    processed_file_path: str | None = Field(
        default=None, description="Path to exported processed chunks JSON file"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the record was created",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the record was last updated",
    )
    error_message: str | None = Field(
        default=None, description="Error details if processing failed"
    )


class ChunkSource(BaseModel):
    """Source attribution object embedded in each ProcessedChunk."""

    model_config = ConfigDict(extra="forbid")

    file_name: str = Field(..., min_length=1, description="Original source file name")
    document_id: str = Field(..., min_length=1, description="Parent document identifier")


class ProcessedChunk(BaseModel):
    """Agreed cross-team contract for processed document chunks."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1, description="Parent document identifier")
    chunk_id: str = Field(..., min_length=1, description="Unique chunk identifier")
    document_title: str = Field(..., description="Document title for this chunk")
    text: str = Field(..., min_length=1, description="Cleaned chunk text content")
    page_start: int = Field(..., ge=1, description="1-based starting page number")
    page_end: int = Field(..., ge=1, description="1-based ending page number")
    section: str = Field(..., description="Detected section heading for this chunk")
    source: ChunkSource = Field(..., description="Source document attribution")

    @model_validator(mode="after")
    def validate_page_range_and_source(self) -> ProcessedChunk:
        """Ensure page_end >= page_start and source.document_id matches document_id."""
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start.")
        if self.source.document_id != self.document_id:
            raise ValueError("source.document_id must match document_id.")
        return self


class DatabaseHealth(BaseModel):
    """Database connectivity status reported by the health endpoint."""

    connected: bool
    database: str
    status: str
    error: str | None = None


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str
    service: str
    version: str
    environment: str
    database: DatabaseHealth


class ErrorResponse(BaseModel):
    """Standardized error payload returned by global exception handlers."""

    error: str
    detail: str
    details: Any = None


class UploadedDocumentResult(BaseModel):
    """Per-file outcome item returned in the multi-PDF upload response."""

    document_id: str | None = Field(
        default=None, description="Assigned or existing document ID, or None on failure"
    )
    file_name: str = Field(..., description="Original uploaded file name")
    status: str = Field(..., description="Result status (uploaded, completed, failed, etc.)")
    duplicate: bool = Field(
        default=False, description="True if an identical file hash already existed"
    )
    error: str | None = Field(
        default=None, description="Validation or processing error message if failed"
    )


class MultiUploadResponse(BaseModel):
    """Consistent response contract for POST /api/documents/upload."""

    message: str
    documents: list[UploadedDocumentResult]
    total_uploaded: int = Field(..., ge=0)
    total_duplicates: int = Field(..., ge=0)
    total_failed: int = Field(..., ge=0)
    document_id: str | None = Field(default=None, description="Primary document ID for single-file compatibility")
    filename: str | None = Field(default=None, description="Primary filename for single-file compatibility")


class SharedEvidence(BaseModel):
    """Agreed cross-team Evidence contract."""

    document_id: str
    chunk_id: str
    page: int
    section: str = "General"
    passage: str


class SharedKnowledgeGraph(BaseModel):
    """Agreed cross-team Knowledge Graph contract."""

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)


class SharedExtractedKnowledge(BaseModel):
    """Agreed cross-team Extracted Knowledge contract."""

    document_id: str
    concepts: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    methodologies: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[dict[str, Any]] = Field(default_factory=list)
    research_problem: str = ""
    objectives: list[dict[str, Any]] = Field(default_factory=list)


class SharedRAGResponse(BaseModel):
    """Agreed cross-team RAG Response contract."""

    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    related_concepts: list[dict[str, Any]] = Field(default_factory=list)


class ProcessDocumentsRequest(BaseModel):
    """Request payload for POST /api/documents/process."""

    document_ids: list[str] = Field(
        ..., min_length=1, description="List of document IDs to process"
    )


class ProcessDocumentItem(BaseModel):
    """Per-document scheduling outcome for POST /api/documents/process."""

    document_id: str
    status: str
    queued: bool
    message: str


class ProcessDocumentsResponse(BaseModel):
    """Response payload for POST /api/documents/process."""

    message: str
    documents: list[ProcessDocumentItem]


class DocumentStatusResponse(BaseModel):
    """Response payload for GET /api/documents/status/{document_id}."""

    model_config = ConfigDict(use_enum_values=True)

    document_id: str
    status: ProcessingStatus
    progress: int | None = Field(default=None, ge=0, le=100)
    stage: str | None = Field(default=None, description="Current processing stage description")
    error_message: str | None = None
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated response payload for GET /api/documents."""

    documents: list[DocumentMetadata]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    skip: int = Field(..., ge=0)
