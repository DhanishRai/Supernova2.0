"""Knowledge and RAG service integration wrapper for the unified backend."""

from __future__ import annotations

import logging
from typing import Any, Optional

from knowledge_storage.api.routes import KnowledgeRAGService, build_service_from_env
from knowledge_storage.api.schemas import (
    KnowledgeQueryRequest,
    KnowledgeQueryResponse,
    ReactFlowGraphResponse,
    StoreKnowledgeRequest,
    StoreKnowledgeResponse,
)

logger = logging.getLogger(__name__)


class KnowledgeService:
    """Provides high-level knowledge storage and grounded retrieval operations."""

    def __init__(self, service: Optional[KnowledgeRAGService] = None) -> None:
        self._service = service or build_service_from_env()

    @property
    def internal_service(self) -> KnowledgeRAGService:
        return self._service

    def store_knowledge(self, request: StoreKnowledgeRequest) -> StoreKnowledgeResponse:
        """Store validated OKF knowledge, vector embeddings, graph nodes, and MongoDB metadata."""
        return self._service.store(request)

    def query_knowledge(self, question: str, document_set_id: str) -> KnowledgeQueryResponse:
        """Answer user questions with strict evidence grounding and verified citations."""
        req = KnowledgeQueryRequest(
            question=question,
            document_set_id=document_set_id,
        )
        return self._service.query(req)

    def get_knowledge_graph(self, document_set_id: str) -> ReactFlowGraphResponse:
        """Fetch React Flow-compatible knowledge graph for a document set."""
        return self._service.get_graph(document_set_id)


def get_knowledge_service() -> KnowledgeService:
    """Dependency provider for KnowledgeService."""
    return KnowledgeService()
