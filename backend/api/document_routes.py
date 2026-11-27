"""API routes for document management and processing."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.database import DatabaseManager, db_manager
from backend.models.schemas import DocumentMetadata
from backend.services.document_service import DocumentService

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_database_manager() -> DatabaseManager:
    """Provide the shared DatabaseManager instance."""
    return db_manager


def get_document_service(
    database: DatabaseManager = Depends(get_database_manager),
) -> DocumentService:
    """Provide a DocumentService backed by the shared DatabaseManager."""
    return DocumentService(database=database)


@router.get(
    "/{document_id}",
    response_model=DocumentMetadata,
    summary="Retrieve document metadata by ID",
)
def get_document_metadata(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentMetadata:
    """Fetch stored metadata for a single document."""
    record = service.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return record
