"""Service for managing document metadata and chunk persistence in MongoDB."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo.collection import Collection

from backend.database import DatabaseManager, db_manager
from backend.models.document import (
    CHUNKS_COLLECTION,
    DOCUMENTS_COLLECTION,
    DocumentRecord,
)
from backend.models.schemas import ProcessedChunk, ProcessingStatus


class DocumentService:
    """Handles persistence and retrieval of document metadata and processed chunks."""

    def __init__(self, database: DatabaseManager | None = None) -> None:
        self._db = database or db_manager

    @property
    def _documents(self) -> Collection[dict[str, Any]]:
        return self._db.get_collection(DOCUMENTS_COLLECTION)

    @property
    def _chunks(self) -> Collection[dict[str, Any]]:
        return self._db.get_collection(CHUNKS_COLLECTION)

    def create_document(self, record: DocumentRecord) -> DocumentRecord:
        """Insert a new document metadata record into MongoDB."""
        self._documents.insert_one(record.to_mongo_doc())
        return record

    def get_document(self, document_id: str) -> DocumentRecord | None:
        """Retrieve a document metadata record by document_id."""
        payload = self._documents.find_one({"document_id": document_id})
        if payload is None:
            return None
        return DocumentRecord.from_mongo_doc(payload)

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Retrieve a document metadata record by SHA-256 file hash."""
        payload = self._documents.find_one({"file_hash": file_hash})
        if payload is None:
            return None
        return DocumentRecord.from_mongo_doc(payload)

    def list_documents(self, limit: int = 100, skip: int = 0) -> list[DocumentRecord]:
        """List stored document metadata records ordered by creation time descending."""
        cursor = (
            self._documents.find({})
            .sort("created_at", -1)
            .skip(max(0, skip))
            .limit(max(1, limit))
        )
        return [DocumentRecord.from_mongo_doc(doc) for doc in cursor]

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

        result = self._documents.find_one_and_update(
            {"document_id": document_id},
            {"$set": set_fields},
            return_document=True,
        )
        if result is None:
            return None
        return DocumentRecord.from_mongo_doc(result)

    def save_chunks(self, document_id: str, chunks: list[ProcessedChunk]) -> int:
        """Replace stored chunks for a document and return the number saved."""
        self._chunks.delete_many({"document_id": document_id})
        if not chunks:
            return 0
        documents = [chunk.model_dump(mode="python") for chunk in chunks]
        self._chunks.insert_many(documents)
        return len(documents)

    def get_chunks(self, document_id: str) -> list[ProcessedChunk]:
        """Retrieve all processed chunks for a document ordered by chunk_id."""
        cursor = self._chunks.find({"document_id": document_id}).sort("chunk_id", 1)
        return [
            ProcessedChunk.model_validate(
                {k: v for k, v in doc.items() if k != "_id"}
            )
            for doc in cursor
        ]
