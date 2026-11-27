"""MongoDB persistence models, repositories, and mock adapter."""

from knowledge.mongo.mock_db import MockMongoCollection, MockMongoDatabase
from knowledge.mongo.models import (
    DocumentMetadataRecord,
    GraphSnapshotRecord,
    KnowledgeBundleRecord,
    ProcessingStatus,
    ProcessingStatusRecord,
)
from knowledge.mongo.repositories import (
    DocumentRepository,
    GraphSnapshotRepository,
    KnowledgeBundleRepository,
    ProcessingStatusRepository,
    get_mongo_database,
)

__all__ = [
    "DocumentMetadataRecord",
    "DocumentRepository",
    "GraphSnapshotRecord",
    "GraphSnapshotRepository",
    "KnowledgeBundleRecord",
    "KnowledgeBundleRepository",
    "MockMongoCollection",
    "MockMongoDatabase",
    "ProcessingStatus",
    "ProcessingStatusRecord",
    "ProcessingStatusRepository",
    "get_mongo_database",
]
