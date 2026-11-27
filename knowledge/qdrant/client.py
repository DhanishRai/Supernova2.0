"""Qdrant client factory supporting remote Qdrant and in-memory mode."""

from __future__ import annotations

import logging
import os
from typing import Optional

from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)


def get_qdrant_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    in_memory: Optional[bool] = None,
) -> QdrantClient:
    """Create a QdrantClient instance from arguments or environment variables."""
    use_memory = (
        in_memory
        if in_memory is not None
        else os.getenv("QDRANT_IN_MEMORY", "false").strip().lower() in {"1", "true", "yes"}
    )
    if use_memory:
        logger.info("Initializing QdrantClient in-memory mode.")
        return QdrantClient(location=":memory:")

    resolved_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    resolved_key = api_key if api_key is not None else (os.getenv("QDRANT_API_KEY") or None)
    logger.info("Connecting QdrantClient to %s", resolved_url)
    return QdrantClient(url=resolved_url, api_key=resolved_key)

