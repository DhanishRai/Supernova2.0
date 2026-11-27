"""API routes for document upload, processing, status tracking, and retrieval."""

from __future__ import annotations

from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from backend.config import Settings, get_settings
from backend.database import DatabaseManager, db_manager
from backend.models.schemas import (
    DocumentListResponse,
    DocumentMetadata,
    DocumentStatusResponse,
    MultiUploadResponse,
    ProcessDocumentItem,
    ProcessDocumentsRequest,
    ProcessDocumentsResponse,
    ProcessedChunk,
    ProcessingStatus,
)
from backend.services.document_service import DatabaseOperationError, DocumentService
from backend.services.processing_service import ProcessingService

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


def get_processing_service(
    document_service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_app_settings),
) -> ProcessingService:
    """Provide a ProcessingService wired with DocumentService and Settings."""
    return ProcessingService(settings=settings, document_service=document_service)


@router.post(
    "/upload",
    response_model=MultiUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload one or more PDF documents",
)
async def upload_documents(
    files: list[UploadFile] = File(default=None, description="One or more PDF files to upload"),
    file: UploadFile | None = File(default=None, description="Single PDF file to upload (frontend convenience)"),
    service: DocumentService = Depends(get_document_service),
) -> MultiUploadResponse:
    """Validate, deduplicate, store on disk, and register uploaded PDFs in MongoDB."""
    all_uploads: list[UploadFile] = []
    if files:
        all_uploads.extend(files)
    if file:
        all_uploads.append(file)

    if not all_uploads:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    payloads: list[tuple[str, str | None, bytes]] = []
    for upload in all_uploads:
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


@router.post(
    "/process",
    response_model=ProcessDocumentsResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Initiate background processing for uploaded documents",
)
def process_documents(
    payload: ProcessDocumentsRequest,
    background_tasks: BackgroundTasks,
    document_service: DocumentService = Depends(get_document_service),
    processing_service: ProcessingService = Depends(get_processing_service),
) -> ProcessDocumentsResponse:
    """Validate document IDs and schedule background processing idempotently."""
    cleaned_ids = [doc_id.strip() for doc_id in payload.document_ids]
    if any(not doc_id for doc_id in cleaned_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document IDs must be non-empty strings.",
        )

    # Deduplicate requested IDs while preserving order
    unique_ids = list(dict.fromkeys(cleaned_ids))
    items: list[ProcessDocumentItem] = []

    try:
        records = []
        for doc_id in unique_ids:
            record = document_service.get_document(doc_id)
            if record is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document '{doc_id}' not found.",
                )
            records.append(record)

        for record in records:
            current_status = str(record.status)
            if current_status == ProcessingStatus.COMPLETED.value:
                items.append(
                    ProcessDocumentItem(
                        document_id=record.document_id,
                        status=current_status,
                        queued=False,
                        message="Document already processed.",
                    )
                )
                continue

            if current_status == ProcessingStatus.PROCESSING.value:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Document '{record.document_id}' is already being processed.",
                )

            if not record.stored_file_path or not Path(record.stored_file_path).exists():
                document_service.update_status(
                    record.document_id,
                    ProcessingStatus.FAILED,
                    error_message="Uploaded PDF file is missing on disk.",
                    updates={"progress": 0},
                )
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Uploaded file for document '{record.document_id}' is missing.",
                )

            if not processing_service.claim_processing(record.document_id):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Document '{record.document_id}' is already being processed.",
                )

            try:
                document_service.update_status(
                    record.document_id,
                    ProcessingStatus.PROCESSING,
                    updates={"progress": 0},
                )
            except Exception:
                processing_service.release_processing(record.document_id)
                raise

            background_tasks.add_task(
                processing_service.run_background_processing,
                record.document_id,
                Path(record.stored_file_path),
                record.file_name,
            )
            items.append(
                ProcessDocumentItem(
                    document_id=record.document_id,
                    status=ProcessingStatus.PROCESSING.value,
                    queued=True,
                    message="Processing started in background.",
                )
            )
    except DatabaseOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database service unavailable: {exc}",
        ) from exc

    return ProcessDocumentsResponse(
        message="Processing request accepted",
        documents=items,
    )


@router.get(
    "/status/{document_id}",
    response_model=DocumentStatusResponse,
    summary="Check processing status of a document",
)
def get_document_status(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentStatusResponse:
    """Return current processing status, progress, error message, and timestamp."""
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

    # Derive a human-readable stage from the status and progress
    _status_val = str(record.status)
    _progress = record.progress or 0
    if _status_val == ProcessingStatus.COMPLETED.value:
        _stage = "Processing completed"
    elif _status_val == ProcessingStatus.FAILED.value:
        _stage = "Processing failed"
    elif _status_val == ProcessingStatus.PROCESSING.value:
        if _progress < 20:
            _stage = "Parsing PDF and extracting text"
        elif _progress < 60:
            _stage = "Detecting sections and cleaning text"
        elif _progress < 85:
            _stage = "Chunking document content"
        else:
            _stage = "Finalizing and saving results"
    else:
        _stage = "Queued for processing"

    return DocumentStatusResponse(
        document_id=record.document_id,
        status=ProcessingStatus(record.status),
        progress=record.progress,
        stage=_stage,
        error_message=record.error_message,
        updated_at=record.updated_at,
    )


@router.get(
    "/{document_id}/chunks",
    response_model=list[ProcessedChunk],
    summary="Retrieve processed chunks for a document",
)
def get_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> list[ProcessedChunk]:
    """Return all structured ProcessedChunk records for a processed document."""
    try:
        record = service.get_document(document_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        return service.get_chunks(document_id)
    except DatabaseOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database service unavailable: {exc}",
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
    """Fetch stored metadata and processing information for a single document."""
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


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents with pagination",
)
def list_documents(
    skip: int = Query(default=0, ge=0, description="Number of records to skip"),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum records to return"),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List documents ordered by creation time descending with pagination."""
    try:
        documents = service.list_documents(limit=limit, skip=skip)
        total = service.count_documents()
    except DatabaseOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database service unavailable: {exc}",
        ) from exc

    return DocumentListResponse(
        documents=documents,
        total=total,
        limit=limit,
        skip=skip,
    )
