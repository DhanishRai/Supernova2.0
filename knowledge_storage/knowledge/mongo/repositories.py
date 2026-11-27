"""Reusable MongoDB repositories for documents, bundles, status, and graph snapshots."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import MongoClient
from pymongo.database import Database

from knowledge.mongo.mock_db import MockMongoDatabase
from knowledge.mongo.models import (
    DocumentMetadataRecord,
    GraphSnapshotRecord,
    KnowledgeBundleRecord,
    ProcessingStatus,
    ProcessingStatusRecord,
)

logger = logging.getLogger(__name__)


def get_mongo_database(
    uri: Optional[str] = None,
    db_name: Optional[str] = None,
    mock_mode: Optional[bool] = None,
) -> Database[Any] | MockMongoDatabase:
    """Return MockMongoDatabase in mock mode, or a PyMongo Database handle."""
    use_mock = (
        mock_mode
        if mock_mode is not None
        else (
            os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}
            or os.getenv("MONGODB_IN_MEMORY", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    resolved_db = db_name or os.getenv("MONGODB_DB_NAME", "knowledge_rag")
    if use_mock:
        logger.info("Using MockMongoDatabase '%s'.", resolved_db)
        return MockMongoDatabase(name=resolved_db)

    resolved_uri = uri or os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    client: MongoClient[Any] = MongoClient(resolved_uri, serverSelectionTimeoutMS=5000)
    return client[resolved_db]


class DocumentRepository:
    """Repository for document metadata records."""

    COLLECTION = "documents"

    def __init__(self, db: Database[Any]) -> None:
        self._col = db[self.COLLECTION]

    def upsert(self, record: DocumentMetadataRecord) -> None:
        """Idempotently upsert document metadata keyed by (document_id, document_set_id)."""
        payload = record.model_dump(mode="json")
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._col.update_one(
            {"document_id": record.document_id, "document_set_id": record.document_set_id},
            {"$set": payload},
            upsert=True,
        )

    def get_by_id(self, document_id: str) -> Optional[DocumentMetadataRecord]:
        doc = self._col.find_one({"document_id": document_id}, {"_id": 0})
        return DocumentMetadataRecord.model_validate(doc) if doc else None

    def list_by_document_set(self, document_set_id: str) -> list[DocumentMetadataRecord]:
        cursor = self._col.find({"document_set_id": document_set_id}, {"_id": 0})
        return [DocumentMetadataRecord.model_validate(d) for d in cursor]

    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        error_message: Optional[str] = None,
    ) -> bool:
        result = self._col.update_one(
            {"document_id": document_id},
            {
                "$set": {
                    "status": status.value,
                    "error_message": error_message,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
        )
        return result.matched_count > 0

    def delete_by_id(self, document_id: str) -> int:
        return self._col.delete_many({"document_id": document_id}).deleted_count


class KnowledgeBundleRepository:
    """Repository for UnifiedKnowledgeBundle metadata records."""

    COLLECTION = "knowledge_bundles"

    def __init__(self, db: Database[Any]) -> None:
        self._col = db[self.COLLECTION]

    def upsert(self, record: KnowledgeBundleRecord) -> None:
        """Idempotently upsert knowledge bundle metadata keyed by bundle_id."""
        payload = record.model_dump(mode="json")
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._col.update_one(
            {"bundle_id": record.bundle_id},
            {"$set": payload},
            upsert=True,
        )

    def get_by_document_set(self, document_set_id: str) -> Optional[KnowledgeBundleRecord]:
        doc = self._col.find_one({"document_set_id": document_set_id}, {"_id": 0})
        return KnowledgeBundleRecord.model_validate(doc) if doc else None

    def update_status(self, bundle_id: str, status: ProcessingStatus) -> bool:
        result = self._col.update_one(
            {"bundle_id": bundle_id},
            {
                "$set": {
                    "status": status.value,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
        )
        return result.matched_count > 0


class ProcessingStatusRepository:
    """Repository for tracking per-stage processing status."""

    COLLECTION = "processing_status"

    def __init__(self, db: Database[Any]) -> None:
        self._col = db[self.COLLECTION]

    def upsert(self, record: ProcessingStatusRecord) -> None:
        """Idempotently upsert a processing job status record."""
        payload = record.model_dump(mode="json")
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._col.update_one(
            {"job_id": record.job_id},
            {"$set": payload},
            upsert=True,
        )

    def get_by_job_id(self, job_id: str) -> Optional[ProcessingStatusRecord]:
        doc = self._col.find_one({"job_id": job_id}, {"_id": 0})
        return ProcessingStatusRecord.model_validate(doc) if doc else None

    def list_by_document_set(self, document_set_id: str) -> list[ProcessingStatusRecord]:
        cursor = self._col.find({"document_set_id": document_set_id}, {"_id": 0})
        return [ProcessingStatusRecord.model_validate(d) for d in cursor]


class GraphSnapshotRepository:
    """Repository for graph snapshot references."""

    COLLECTION = "graph_snapshots"

    def __init__(self, db: Database[Any]) -> None:
        self._col = db[self.COLLECTION]

    def save_snapshot(self, record: GraphSnapshotRecord) -> None:
        """Idempotently upsert a graph snapshot reference."""
        self._col.update_one(
            {"snapshot_id": record.snapshot_id},
            {"$set": record.model_dump(mode="json")},
            upsert=True,
        )

    def get_latest_for_document_set(
        self, document_set_id: str
    ) -> Optional[GraphSnapshotRecord]:
        doc = self._col.find_one(
            {"document_set_id": document_set_id},
            {"_id": 0},
            sort=[("created_at", -1)],
        )
        return GraphSnapshotRecord.model_validate(doc) if doc else None

    def list_for_document_set(self, document_set_id: str) -> list[GraphSnapshotRecord]:
        cursor = self._col.find(
            {"document_set_id": document_set_id},
            {"_id": 0},
        ).sort("created_at", -1)
        return [GraphSnapshotRecord.model_validate(d) for d in cursor]

