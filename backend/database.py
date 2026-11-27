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
        self._is_mock: bool = False
        self._connection_error: str | None = None

    @property
    def is_initialized(self) -> bool:
        """Return whether the MongoDB client has been instantiated."""
        return self._client is not None

    @property
    def is_mock(self) -> bool:
        """Return whether fallback in-memory storage is active."""
        return self._is_mock

    def connect(self) -> None:
        """Initialize the MongoDB client if not already connected."""
        if self._client is not None:
            return

        import os
        use_memory = (
            os.getenv("MONGODB_IN_MEMORY", "false").strip().lower() in {"1", "true", "yes"}
            or os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}
        )
        if use_memory:
            try:
                import mongomock
                self._client = mongomock.MongoClient()
                self._is_mock = True
                logger.info("MongoDB client initialized with in-memory mongomock.")
                return
            except ImportError:
                pass

        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self._settings.mongodb_uri,
                serverSelectionTimeoutMS=2500,
                connectTimeoutMS=2500,
            )
            client.admin.command("ping")
            self._client = client
            self._is_mock = False
            self._connection_error = None
            logger.info(
                "Live MongoDB client connected to '%s'",
                self._settings.mongodb_database,
            )
        except Exception as exc:
            self._connection_error = str(exc)
            logger.warning(
                "Live MongoDB connection failed (%s); falling back to in-memory mongomock.",
                exc,
            )
            try:
                import mongomock
                self._client = mongomock.MongoClient()
                self._is_mock = True
            except ImportError:
                self._client = client
                self._is_mock = False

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
        if self._client is None:
            self.connect()

        if self._is_mock:
            return {
                "connected": False,
                "fallback": True,
                "database": self._settings.mongodb_database,
                "status": "in_memory_fallback",
                "error": self._connection_error,
            }

        try:
            assert self._client is not None
            self._client.admin.command("ping")
            return {
                "connected": True,
                "fallback": False,
                "database": self._settings.mongodb_database,
                "status": "up",
                "error": None,
            }
        except Exception as exc:
            logger.warning("MongoDB health check failed: %s", exc)
            return {
                "connected": False,
                "fallback": self._is_mock,
                "database": self._settings.mongodb_database,
                "status": "down",
                "error": str(exc),
            }


db_manager = DatabaseManager()
