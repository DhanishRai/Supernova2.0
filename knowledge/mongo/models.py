"""MongoDB Pydantic models for application persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from knowledge.okf.schema import Document, UnifiedKnowledgeBundle


class ProcessingStatus(str, Enum):
    """Lifecycle states for document and bundle processing."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentMetadataRecord(BaseModel):
    """Persisted document metadata record in MongoDB."""

    document_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    file_name: str = Field(..., min_length=1)
    title: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    total_pages: Optional[int] = None
    chunk_count: int = Field(default=0, ge=0)
    status: ProcessingStatus = ProcessingStatus.PENDING
    error_message: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_document(
        cls,
        doc: Document,
        status: ProcessingStatus = ProcessingStatus.COMPLETED,
    ) -> "DocumentMetadataRecord":
        return cls(
            document_id=doc.document_id,
            document_set_id=doc.document_set_id,
            file_name=doc.file_name,
            title=doc.title,
            authors=list(doc.authors),
            year=doc.year,
            total_pages=doc.total_pages,
            chunk_count=len(doc.chunks),
            status=status,
            metadata=dict(doc.metadata),
        )


class KnowledgeBundleRecord(BaseModel):
    """Persisted UnifiedKnowledgeBundle metadata summary in MongoDB."""

    bundle_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    schema_version: str = "1.0.0"
    document_ids: list[str] = Field(default_factory=list)
    entity_counts: dict[str, int] = Field(default_factory=dict)
    relationship_count: int = Field(default=0, ge=0)
    status: ProcessingStatus = ProcessingStatus.COMPLETED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_bundle(
        cls,
        bundle: UnifiedKnowledgeBundle,
        bundle_id: Optional[str] = None,
        status: ProcessingStatus = ProcessingStatus.COMPLETED,
    ) -> "KnowledgeBundleRecord":
        return cls(
            bundle_id=bundle_id or f"bundle_{bundle.document_set_id}",
            document_set_id=bundle.document_set_id,
            schema_version=bundle.schema_version,
            document_ids=[d.document_id for d in bundle.documents],
            entity_counts={
                "concepts": len(bundle.concepts),
                "research_problems": len(bundle.research_problems),
                "objectives": len(bundle.objectives),
                "methodologies": len(bundle.methodologies),
                "findings": len(bundle.findings),
                "limitations": len(bundle.limitations),
                "research_gaps": len(bundle.research_gaps),
            },
            relationship_count=len(bundle.relationships),
            status=status,
        )


class ProcessingStatusRecord(BaseModel):
    """Tracks processing status per stage for a document or document set."""

    job_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    document_id: Optional[str] = None
    stage: str = Field(..., min_length=1, description="e.g. okf_build, embedding, qdrant_upsert")
    status: ProcessingStatus = ProcessingStatus.PENDING
    details: dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GraphSnapshotRecord(BaseModel):
    """Reference to a persisted NetworkX knowledge graph snapshot."""

    snapshot_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    storage_path: str = Field(..., min_length=1)
    node_count: int = Field(default=0, ge=0)
    edge_count: int = Field(default=0, ge=0)
    checksum: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

