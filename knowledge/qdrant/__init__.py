"""Qdrant vector database integration with interchangeable mock adapter."""

from __future__ import annotations

import os
from typing import Optional

from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.collections import (
    DEFAULT_EMBEDDING_DIM,
    CollectionNames,
    ensure_collections,
    get_collection_names,
)
from knowledge.qdrant.mock_store import MockQdrantVectorStore, VectorStoreProtocol
from knowledge.qdrant.vector_store import QdrantVectorStore, VectorSearchHit, deterministic_point_id


def get_vector_store(
    mock_mode: Optional[bool] = None,
    vector_size: int = DEFAULT_EMBEDDING_DIM,
    prefix: Optional[str] = None,
) -> VectorStoreProtocol:
    """Return MockQdrantVectorStore in mock mode, or QdrantVectorStore otherwise."""
    use_mock = (
        mock_mode
        if mock_mode is not None
        else os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}
    )
    if use_mock:
        return MockQdrantVectorStore(vector_size=vector_size, prefix=prefix)
    client = get_qdrant_client()
    return QdrantVectorStore(client=client, vector_size=vector_size, prefix=prefix)


__all__ = [
    "CollectionNames",
    "DEFAULT_EMBEDDING_DIM",
    "MockQdrantVectorStore",
    "QdrantVectorStore",
    "VectorSearchHit",
    "VectorStoreProtocol",
    "deterministic_point_id",
    "ensure_collections",
    "get_collection_names",
    "get_qdrant_client",
    "get_vector_store",
]
