"""MongoDB connection management and health verification."""

from __future__ import annotations

import logging
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import PyMongoError

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages the MongoDB client lifecycle and collection access."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: MongoClient[dict[str, Any]] | None = None

    @property
    def is_initialized(self) -> bool:
        """Return whether the MongoDB client has been instantiated."""
        return self._client is not None

    def connect(self) -> None:
        """Initialize the MongoDB client if not already connected."""
        if self._client is not None:
            return
        self._client = MongoClient(
            self._settings.mongodb_uri,
            serverSelectionTimeoutMS=3000,
            connectTimeoutMS=3000,
        )
        logger.info(
            "MongoDB client initialized for database '%s'",
            self._settings.mongodb_database,
        )

    def close(self) -> None:
        """Close the MongoDB client connection if open."""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("MongoDB client connection closed")

    def get_database(self) -> Database[dict[str, Any]]:
        """Return the configured MongoDB database instance."""
        if self._client is None:
            self.connect()
        assert self._client is not None
        return self._client[self._settings.mongodb_database]

    def get_collection(self, name: str) -> Collection[dict[str, Any]]:
        """Return a MongoDB collection from the configured database."""
        return self.get_database()[name]

    def ensure_indexes(self) -> None:
        """Create required MongoDB indexes for document metadata storage."""
        documents = self.get_collection("documents")
        documents.create_index([("document_id", ASCENDING)], unique=True)
        documents.create_index([("file_hash", ASCENDING)])
        documents.create_index([("status", ASCENDING)])

        chunks = self.get_collection("chunks")
        chunks.create_index([("chunk_id", ASCENDING)], unique=True)
        chunks.create_index([("document_id", ASCENDING)])

    def check_health(self) -> dict[str, Any]:
        """Ping MongoDB and return connectivity status details."""
        try:
            if self._client is None:
                self.connect()
            assert self._client is not None
            self._client.admin.command("ping")
            return {
                "connected": True,
                "database": self._settings.mongodb_database,
                "status": "up",
                "error": None,
            }
        except PyMongoError as exc:
            logger.warning("MongoDB health check failed: %s", exc)
            return {
                "connected": False,
                "database": self._settings.mongodb_database,
                "status": "down",
                "error": str(exc),
            }


db_manager = DatabaseManager()
