"""Qdrant collection definitions and idempotent setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM = 768


@dataclass(frozen=True)
class CollectionNames:
    """Separate Qdrant collections for document chunks and structured knowledge."""

    chunks: str
    structured_knowledge: str


def get_collection_names(prefix: Optional[str] = None) -> CollectionNames:
    """Resolve Qdrant collection names from prefix or environment variables."""
    resolved_prefix = prefix if prefix is not None else os.getenv("QDRANT_COLLECTION_PREFIX", "okf_")
    return CollectionNames(
        chunks=f"{resolved_prefix}chunks",
        structured_knowledge=f"{resolved_prefix}knowledge",
    )


def ensure_collections(
    client: QdrantClient,
    vector_size: int = DEFAULT_EMBEDDING_DIM,
    prefix: Optional[str] = None,
) -> CollectionNames:
    """Idempotently create separate Qdrant collections for chunks and structured knowledge."""
    names = get_collection_names(prefix)
    existing = {c.name for c in client.get_collections().collections}

    for collection_name in (names.chunks, names.structured_knowledge):
        if collection_name not in existing:
            logger.info("Creating Qdrant collection '%s' (dim=%d).", collection_name, vector_size)
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            _create_payload_indexes(client, collection_name)
    return names


def _create_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """Create payload indexes for document_id, document_set_id, chunk_id, and entity_type."""
    for field_name in ("document_id", "document_set_id", "chunk_id", "entity_type"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception as exc:
            logger.debug("Skipping payload index '%s' on '%s': %s", field_name, collection_name, exc)

