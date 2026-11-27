"""Qdrant vector store with deterministic IDs, upsert, search, filter, update, and delete."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointIdsList,
    PointStruct,
)

from knowledge.okf.schema import DocumentChunk, _BaseKnowledgeEntity
from knowledge.qdrant.collections import CollectionNames, DEFAULT_EMBEDDING_DIM, ensure_collections

logger = logging.getLogger(__name__)


class VectorSearchHit(BaseModel):
    """Normalized vector search or filter result from Qdrant."""

    point_id: str
    score: Optional[float] = None
    collection: str
    payload: dict[str, Any] = Field(default_factory=dict)


def deterministic_point_id(
    document_set_id: str,
    document_id: str,
    record_type: str,
    record_id: str,
) -> str:
    """Generate a deterministic UUID5 point ID to prevent duplicate vectors on retries."""
    key = f"{document_set_id}:{document_id}:{record_type}:{record_id}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


class QdrantVectorStore:
    """Vector store backed exclusively by Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        vector_size: int = DEFAULT_EMBEDDING_DIM,
        prefix: Optional[str] = None,
    ) -> None:
        self._client = client
        self._vector_size = vector_size
        self._collections: CollectionNames = ensure_collections(
            client=self._client,
            vector_size=vector_size,
            prefix=prefix,
        )

    @property
    def collections(self) -> CollectionNames:
        """Return resolved Qdrant collection names."""
        return self._collections

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Upsert DocumentChunk vectors preserving required metadata and content."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings):
            self._validate_dim(vector)
            pid = deterministic_point_id(
                chunk.document_set_id,
                chunk.document_id,
                "chunk",
                chunk.chunk_id,
            )
            payload = {
                "record_type": "chunk",
                "document_id": chunk.document_id,
                "document_set_id": chunk.document_set_id,
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
                "content": chunk.text,
                "file_name": chunk.file_name,
                "section": chunk.section,
            }
            points.append(PointStruct(id=pid, vector=vector, payload=payload))

        self._client.upsert(collection_name=self._collections.chunks, points=points)
        logger.info("Upserted %d chunk vectors into '%s'.", len(points), self._collections.chunks)
        return len(points)

    def upsert_structured_knowledge(
        self,
        entities: list[_BaseKnowledgeEntity],
        embeddings: list[list[float]],
        document_set_id: str,
    ) -> int:
        """Upsert structured OKF entity vectors preserving source metadata and content."""
        if len(entities) != len(embeddings):
            raise ValueError(
                f"Entity count ({len(entities)}) does not match embedding count ({len(embeddings)})."
            )
        if not entities:
            return 0

        points: list[PointStruct] = []
        for entity, vector in zip(entities, embeddings):
            self._validate_dim(vector)
            pid = deterministic_point_id(
                document_set_id,
                entity.document_id,
                "knowledge",
                entity.id,
            )
            first_ev = entity.evidence_references[0] if entity.evidence_references else None
            content = f"{entity.name}: {entity.description}" if entity.description else entity.name
            payload = {
                "record_type": "structured_knowledge",
                "entity_id": entity.id,
                "entity_type": entity.entity_type,
                "name": entity.name,
                "document_id": entity.document_id,
                "document_set_id": document_set_id,
                "chunk_id": first_ev.chunk_id if first_ev else None,
                "page_number": first_ev.page_number if first_ev else None,
                "content": content,
                "evidence_chunk_ids": [ev.chunk_id for ev in entity.evidence_references],
                "confidence": entity.confidence,
            }
            points.append(PointStruct(id=pid, vector=vector, payload=payload))

        self._client.upsert(
            collection_name=self._collections.structured_knowledge,
            points=points,
        )
        logger.info(
            "Upserted %d structured knowledge vectors into '%s'.",
            len(points),
            self._collections.structured_knowledge,
        )
        return len(points)

    def search_chunks(
        self,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]:
        """Semantic search over document chunks with optional document/set filters."""
        return self._search(
            collection_name=self._collections.chunks,
            query_vector=query_vector,
            document_id=document_id,
            document_set_id=document_set_id,
            limit=limit,
            score_threshold=score_threshold,
        )

    def search_knowledge(
        self,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]:
        """Semantic search over structured knowledge with optional metadata filters."""
        return self._search(
            collection_name=self._collections.structured_knowledge,
            query_vector=query_vector,
            document_id=document_id,
            document_set_id=document_set_id,
            entity_type=entity_type,
            limit=limit,
            score_threshold=score_threshold,
        )

    def filter_points(
        self,
        collection_name: str,
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[VectorSearchHit]:
        """Filter stored points by metadata without requiring a query vector."""
        query_filter = self._build_filter(
            document_id=document_id,
            document_set_id=document_set_id,
            entity_type=entity_type,
        )
        records, _ = self._client.scroll(
            collection_name=collection_name,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            VectorSearchHit(
                point_id=str(rec.id),
                score=None,
                collection=collection_name,
                payload=dict(rec.payload or {}),
            )
            for rec in records
        ]

    def update_payload(
        self,
        collection_name: str,
        point_id: str,
        payload_updates: dict[str, Any],
    ) -> None:
        """Update payload metadata fields for an existing point."""
        self._client.set_payload(
            collection_name=collection_name,
            payload=payload_updates,
            points=[point_id],
        )

    def delete_point(self, collection_name: str, point_id: str) -> None:
        """Delete a single point by its deterministic point ID."""
        self._client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=[point_id]),
        )

    def delete_by_document(self, document_id: str) -> None:
        """Delete all vectors for a given document_id across both collections."""
        doc_filter = self._build_filter(document_id=document_id)
        assert doc_filter is not None
        selector = FilterSelector(filter=doc_filter)
        for col in (self._collections.chunks, self._collections.structured_knowledge):
            self._client.delete(collection_name=col, points_selector=selector)

    def delete_by_document_set(self, document_set_id: str) -> None:
        """Delete all vectors for a given document_set_id across both collections."""
        set_filter = self._build_filter(document_set_id=document_set_id)
        assert set_filter is not None
        selector = FilterSelector(filter=set_filter)
        for col in (self._collections.chunks, self._collections.structured_knowledge):
            self._client.delete(collection_name=col, points_selector=selector)

    def count_points(self, collection_name: str) -> int:
        """Return exact count of points in a collection."""
        return self._client.count(collection_name=collection_name, exact=True).count

    def _validate_dim(self, vector: list[float]) -> None:
        if len(vector) != self._vector_size:
            raise ValueError(
                f"Vector dimension {len(vector)} does not match collection size {self._vector_size}."
            )

    @staticmethod
    def _build_filter(
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
    ) -> Optional[Filter]:
        conditions: list[FieldCondition] = []
        if document_id:
            conditions.append(
                FieldCondition(key="document_id", match=MatchValue(value=document_id))
            )
        if document_set_id:
            conditions.append(
                FieldCondition(key="document_set_id", match=MatchValue(value=document_set_id))
            )
        if entity_type:
            conditions.append(
                FieldCondition(key="entity_type", match=MatchValue(value=entity_type))
            )
        return Filter(must=conditions) if conditions else None

    def _search(
        self,
        collection_name: str,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]:
        self._validate_dim(query_vector)
        query_filter = self._build_filter(
            document_id=document_id,
            document_set_id=document_set_id,
            entity_type=entity_type,
        )
        response = self._client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [
            VectorSearchHit(
                point_id=str(pt.id),
                score=float(pt.score),
                collection=collection_name,
                payload=dict(pt.payload or {}),
            )
            for pt in response.points
        ]

