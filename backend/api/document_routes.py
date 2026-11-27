"""API routes for document upload, metadata retrieval, and processing."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.config import Settings, get_settings
from backend.database import DatabaseManager, db_manager
from backend.models.schemas import DocumentMetadata, MultiUploadResponse
from backend.services.document_service import DatabaseOperationError, DocumentService

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_database_manager() -> DatabaseManager:
    """Provide the shared DatabaseManager instance."""
    return db_manager


def get_app_settings() -> Settings:
    """Provide the application settings instance."""
    return get_settings()


def get_document_service(
    database: DatabaseManager = Depends(get_database_manager),
    settings: Settings = Depends(get_app_settings),
) -> DocumentService:
    """Provide a DocumentService backed by the shared DatabaseManager and Settings."""
    return DocumentService(database=database, settings=settings)


@router.post(
    "/upload",
    response_model=MultiUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload one or more PDF documents",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more PDF files to upload"),
    service: DocumentService = Depends(get_document_service),
) -> MultiUploadResponse:
    """Validate, deduplicate, store on disk, and register uploaded PDFs in MongoDB."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    payloads: list[tuple[str, str | None, bytes]] = []
    for upload in files:
        content = await upload.read()
        payloads.append(
            (upload.filename or "unnamed.pdf", upload.content_type, content)
        )

    try:
        return service.upload_documents(payloads)
    except DatabaseOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database service unavailable during upload: {exc}",
        ) from exc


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
    try:
        record = service.get_document(document_id)
    except DatabaseOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database service unavailable: {exc}",
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return record
