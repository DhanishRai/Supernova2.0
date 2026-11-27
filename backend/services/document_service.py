"""Service for managing document uploads, validation, and MongoDB metadata."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from backend.config import Settings, get_settings
from backend.database import DatabaseManager, db_manager
from backend.document_processing.duplicate_detector import DuplicateDetector
from backend.models.document import (
    CHUNKS_COLLECTION,
    DOCUMENTS_COLLECTION,
    DocumentRecord,
)
from backend.models.schemas import (
    MultiUploadResponse,
    ProcessedChunk,
    ProcessingStatus,
    UploadedDocumentResult,
)

logger = logging.getLogger(__name__)

ALLOWED_PDF_MIME_TYPES = {"application/pdf", "application/x-pdf"}
PDF_SIGNATURE = b"%PDF-"


class DatabaseOperationError(RuntimeError):
    """Raised when a MongoDB operation fails."""


class PDFValidationError(ValueError):
    """Raised when an uploaded file fails PDF validation checks."""


class DocumentService:
    """Handles PDF upload validation, storage, and MongoDB metadata persistence."""

    def __init__(
        self,
        database: DatabaseManager | None = None,
        settings: Settings | None = None,
        duplicate_detector: DuplicateDetector | None = None,
    ) -> None:
        self._db = database or db_manager
        self._settings = settings or get_settings()
        self._duplicate_detector = duplicate_detector or DuplicateDetector()

    @property
    def _documents(self) -> Collection[dict[str, Any]]:
        return self._db.get_collection(DOCUMENTS_COLLECTION)

    @property
    def _chunks(self) -> Collection[dict[str, Any]]:
        return self._db.get_collection(CHUNKS_COLLECTION)

    @staticmethod
    def generate_document_id() -> str:
        """Generate a readable unique document identifier."""
        return f"doc_{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _sanitize_filename(file_name: str) -> str:
        """Sanitize an uploaded filename to prevent path traversal or unsafe chars."""
        base_name = Path(file_name).name or "document.pdf"
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
        if not sanitized.lower().endswith(".pdf"):
            sanitized = f"{sanitized}.pdf"
        return sanitized

    def validate_pdf(
        self,
        file_name: str,
        content_type: str | None,
        content: bytes,
    ) -> int:
        """Validate extension, MIME type, size, signature, and PDF integrity.

        Returns the verified page count of the PDF.
        """
        if Path(file_name).suffix.lower() != ".pdf":
            raise PDFValidationError("Invalid file extension. Only .pdf files are allowed.")

        normalized_mime = (content_type or "").split(";")[0].strip().lower()
        if normalized_mime not in ALLOWED_PDF_MIME_TYPES:
            raise PDFValidationError(
                f"Invalid MIME type '{content_type}'. Expected application/pdf."
            )

        if not content:
            raise PDFValidationError("Uploaded file is empty.")

        if len(content) > self._settings.max_file_size_bytes:
            raise PDFValidationError(
                f"File exceeds maximum allowed size of {self._settings.max_file_size_mb} MB."
            )

        if not content.startswith(PDF_SIGNATURE):
            raise PDFValidationError("Invalid PDF signature. File is not a valid PDF.")

        try:
            with pymupdf.open(stream=content, filetype="pdf") as doc:
                if doc.page_count < 1:
                    raise PDFValidationError("PDF contains zero pages.")
                doc.load_page(0)
                return doc.page_count
        except PDFValidationError:
            raise
        except Exception as exc:
            raise PDFValidationError(f"Corrupted or unreadable PDF file: {exc}") from exc

    def upload_single_pdf(
        self,
        file_name: str,
        content_type: str | None,
        content: bytes,
    ) -> UploadedDocumentResult:
        """Validate, deduplicate, store on disk, and record metadata for one PDF."""
        try:
            page_count = self.validate_pdf(file_name, content_type, content)
        except PDFValidationError as exc:
            logger.warning("PDF validation failed for '%s': %s", file_name, exc)
            return UploadedDocumentResult(
                document_id=None,
                file_name=file_name,
                status=ProcessingStatus.FAILED.value,
                duplicate=False,
                error=str(exc),
            )

        dup_check = self._duplicate_detector.check_duplicate(
            content, self.get_document_by_hash
        )
        if dup_check.is_duplicate and dup_check.existing_document is not None:
            existing = dup_check.existing_document
            logger.info(
                "Duplicate upload detected for '%s' -> existing '%s'",
                file_name,
                existing.document_id,
            )
            return UploadedDocumentResult(
                document_id=existing.document_id,
                file_name=file_name,
                status=str(existing.status),
                duplicate=True,
            )

        document_id = self.generate_document_id()
        safe_name = self._sanitize_filename(file_name)
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = self._settings.upload_dir / f"{document_id}_{safe_name}"
        stored_path.write_bytes(content)

        record = DocumentRecord(
            document_id=document_id,
            file_name=file_name,
            stored_file_path=str(stored_path),
            file_hash=dup_check.file_hash,
            file_size=len(content),
            status=ProcessingStatus.UPLOADED,
            page_count=page_count,
        )

        try:
            self.create_document(record)
        except DatabaseOperationError:
            stored_path.unlink(missing_ok=True)
            raise

        logger.info("Stored uploaded PDF '%s' as '%s'", file_name, document_id)
        return UploadedDocumentResult(
            document_id=document_id,
            file_name=file_name,
            status=ProcessingStatus.UPLOADED.value,
            duplicate=False,
        )

    def upload_documents(
        self,
        files: list[tuple[str, str | None, bytes]],
    ) -> MultiUploadResponse:
        """Process a batch of uploaded PDFs and return a structured summary."""
        results: list[UploadedDocumentResult] = []
        total_uploaded = 0
        total_duplicates = 0
        total_failed = 0

        for file_name, content_type, content in files:
            result = self.upload_single_pdf(file_name, content_type, content)
            results.append(result)
            if result.status == ProcessingStatus.FAILED.value:
                total_failed += 1
            elif result.duplicate:
                total_duplicates += 1
            else:
                total_uploaded += 1

        first_doc = results[0] if results else None
        return MultiUploadResponse(
            message="Upload completed",
            documents=results,
            total_uploaded=total_uploaded,
            total_duplicates=total_duplicates,
            total_failed=total_failed,
            document_id=first_doc.document_id if first_doc else None,
            filename=first_doc.file_name if first_doc else None,
        )

    def create_document(self, record: DocumentRecord) -> DocumentRecord:
        """Insert a new document metadata record into MongoDB."""
        try:
            self._documents.insert_one(record.to_mongo_doc())
            return record
        except PyMongoError as exc:
            logger.error("MongoDB error inserting document '%s': %s", record.document_id, exc)
            raise DatabaseOperationError(f"Database insert failed: {exc}") from exc

    def get_document(self, document_id: str) -> DocumentRecord | None:
        """Retrieve a document metadata record by document_id."""
        try:
            payload = self._documents.find_one({"document_id": document_id})
        except PyMongoError as exc:
            logger.error("MongoDB error fetching document '%s': %s", document_id, exc)
            raise DatabaseOperationError(f"Database query failed: {exc}") from exc
        if payload is None:
            return None
        return DocumentRecord.from_mongo_doc(payload)

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Retrieve a document metadata record by SHA-256 file hash."""
        try:
            payload = self._documents.find_one({"file_hash": file_hash})
        except PyMongoError as exc:
            logger.error("MongoDB error querying file hash '%s': %s", file_hash, exc)
            raise DatabaseOperationError(f"Database query failed: {exc}") from exc
        if payload is None:
            return None
        return DocumentRecord.from_mongo_doc(payload)

    def list_documents(self, limit: int = 100, skip: int = 0) -> list[DocumentRecord]:
        """List stored document metadata records ordered by creation time descending."""
        try:
            cursor = (
                self._documents.find({})
                .sort("created_at", -1)
                .skip(max(0, skip))
                .limit(max(1, limit))
            )
            return [DocumentRecord.from_mongo_doc(doc) for doc in cursor]
        except PyMongoError as exc:
            logger.error("MongoDB error listing documents: %s", exc)
            raise DatabaseOperationError(f"Database query failed: {exc}") from exc

    def count_documents(self) -> int:
        """Return total count of stored document metadata records."""
        try:
            return int(self._documents.count_documents({}))
        except PyMongoError as exc:
            logger.error("MongoDB error counting documents: %s", exc)
            raise DatabaseOperationError(f"Database count failed: {exc}") from exc

    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        *,
        error_message: str | None = None,
        updates: dict[str, Any] | None = None,
    ) -> DocumentRecord | None:
        """Update the processing status and optional metadata fields of a document."""
        set_fields: dict[str, Any] = {
            "status": status.value if isinstance(status, ProcessingStatus) else status,
            "updated_at": datetime.now(timezone.utc),
            "error_message": error_message,
        }
        if updates:
            set_fields.update(updates)

        try:
            result = self._documents.find_one_and_update(
                {"document_id": document_id},
                {"$set": set_fields},
                return_document=True,
            )
        except PyMongoError as exc:
            logger.error("MongoDB error updating document '%s': %s", document_id, exc)
            raise DatabaseOperationError(f"Database update failed: {exc}") from exc
        if result is None:
            return None
        return DocumentRecord.from_mongo_doc(result)

    def save_chunks(self, document_id: str, chunks: list[ProcessedChunk]) -> int:
        """Replace stored chunks for a document and return the number saved."""
        try:
            self._chunks.delete_many({"document_id": document_id})
            if not chunks:
                return 0
            documents = [chunk.model_dump(mode="python") for chunk in chunks]
            self._chunks.insert_many(documents)
            return len(documents)
        except PyMongoError as exc:
            logger.error("MongoDB error saving chunks for '%s': %s", document_id, exc)
            raise DatabaseOperationError(f"Database chunk save failed: {exc}") from exc

    def get_chunks(self, document_id: str) -> list[ProcessedChunk]:
        """Retrieve all processed chunks for a document ordered by chunk_id."""
        try:
            cursor = self._chunks.find({"document_id": document_id}).sort("chunk_id", 1)
            return [
                ProcessedChunk.model_validate(
                    {k: v for k, v in doc.items() if k != "_id"}
                )
                for doc in cursor
            ]
        except PyMongoError as exc:
            logger.error("MongoDB error fetching chunks for '%s': %s", document_id, exc)
            raise DatabaseOperationError(f"Database chunk query failed: {exc}") from exc
