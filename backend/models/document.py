"""MongoDB document persistence models and serialization helpers."""

from __future__ import annotations

from typing import Any

from backend.models.schemas import DocumentMetadata

DOCUMENTS_COLLECTION = "documents"
CHUNKS_COLLECTION = "chunks"


class DocumentRecord(DocumentMetadata):
    """MongoDB-backed document metadata model with serialization helpers."""

    def to_mongo_doc(self) -> dict[str, Any]:
        """Serialize the document metadata into a MongoDB-compatible dictionary."""
        return self.model_dump(mode="python")

    @classmethod
    def from_mongo_doc(cls, payload: dict[str, Any]) -> DocumentRecord:
        """Construct a DocumentRecord from a raw MongoDB document."""
        cleaned = {key: value for key, value in payload.items() if key != "_id"}
        return cls.model_validate(cleaned)
