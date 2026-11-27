"""Pydantic schemas and database models."""

from backend.models.document import CHUNKS_COLLECTION, DOCUMENTS_COLLECTION, DocumentRecord
from backend.models.schemas import (
    ChunkSource,
    DatabaseHealth,
    DocumentListResponse,
    DocumentMetadata,
    DocumentStatusResponse,
    ErrorResponse,
    HealthResponse,
    MultiUploadResponse,
    ProcessDocumentItem,
    ProcessDocumentsRequest,
    ProcessDocumentsResponse,
    ProcessedChunk,
    ProcessingStatus,
    UploadedDocumentResult,
)

__all__ = [
    "CHUNKS_COLLECTION",
    "ChunkSource",
    "DOCUMENTS_COLLECTION",
    "DatabaseHealth",
    "DocumentListResponse",
    "DocumentMetadata",
    "DocumentRecord",
    "DocumentStatusResponse",
    "ErrorResponse",
    "HealthResponse",
    "MultiUploadResponse",
    "ProcessDocumentItem",
    "ProcessDocumentsRequest",
    "ProcessDocumentsResponse",
    "ProcessedChunk",
    "ProcessingStatus",
    "UploadedDocumentResult",
]
