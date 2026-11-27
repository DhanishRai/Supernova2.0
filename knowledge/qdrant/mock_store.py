"""In-memory mock Qdrant adapter implementing the common VectorStoreProtocol interface."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Protocol, runtime_checkable

from knowledge.okf.schema import DocumentChunk, _BaseKnowledgeEntity
from knowledge.qdrant.collections import CollectionNames, DEFAULT_EMBEDDING_DIM, get_collection_names
from knowledge.qdrant.vector_store import VectorSearchHit, deterministic_point_id

logger = logging.getLogger(__name__)


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Common interface shared by QdrantVectorStore and MockQdrantVectorStore."""

    @property
    def collections(self) -> CollectionNames: ...

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int: ...

    def upsert_structured_knowledge(
        self,
        entities: list[_BaseKnowledgeEntity],
        embeddings: list[list[float]],
        document_set_id: str,
    ) -> int: ...

    def search_chunks(
        self,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]: ...

    def search_knowledge(
        self,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]: ...

    def filter_points(
        self,
        collection_name: str,
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[VectorSearchHit]: ...

    def update_payload(
        self,
        collection_name: str,
        point_id: str,
        payload_updates: dict[str, Any],
    ) -> None: ...

    def delete_point(self, collection_name: str, point_id: str) -> None: ...

    def delete_by_document(self, document_id: str) -> None: ...

    def delete_by_document_set(self, document_set_id: str) -> None: ...

    def count_points(self, collection_name: str) -> int: ...


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class MockQdrantVectorStore:
    """Pure-Python mock Qdrant adapter for credential-free local testing."""

    def __init__(
        self,
        vector_size: int = DEFAULT_EMBEDDING_DIM,
        prefix: Optional[str] = None,
    ) -> None:
        self._vector_size = vector_size
        self._collections = get_collection_names(prefix)
        self._store: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {
            self._collections.chunks: {},
            self._collections.structured_knowledge: {},
        }
        logger.info("Initialized MockQdrantVectorStore (dim=%d).", vector_size)

    @property
    def collections(self) -> CollectionNames:
        return self._collections

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        col = self._store[self._collections.chunks]
        for chunk, vec in zip(chunks, embeddings):
            self._validate_dim(vec)
            pid = deterministic_point_id(
                chunk.document_set_id, chunk.document_id, "chunk", chunk.chunk_id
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
            col[pid] = (list(vec), payload)
        return len(chunks)

    def upsert_structured_knowledge(
        self,
        entities: list[_BaseKnowledgeEntity],
        embeddings: list[list[float]],
        document_set_id: str,
    ) -> int:
        if len(entities) != len(embeddings):
            raise ValueError(
                f"Entity count ({len(entities)}) does not match embedding count ({len(embeddings)})."
            )
        col = self._store[self._collections.structured_knowledge]
        for entity, vec in zip(entities, embeddings):
            self._validate_dim(vec)
            pid = deterministic_point_id(
                document_set_id, entity.document_id, "knowledge", entity.id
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
            col[pid] = (list(vec), payload)
        return len(entities)

    def search_chunks(
        self,
        query_vector: list[float],
        document_id: Optional[str] = None,
        document_set_id: Optional[str] = None,
        limit: int = 10,
        score_threshold: Optional[float] = None,
    ) -> list[VectorSearchHit]:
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
        col = self._store.get(collection_name, {})
        hits: list[VectorSearchHit] = []
        for pid, (_, payload) in col.items():
            if self._matches(payload, document_id, document_set_id, entity_type):
                hits.append(
                    VectorSearchHit(
                        point_id=pid,
                        score=None,
                        collection=collection_name,
                        payload=dict(payload),
                    )
                )
            if len(hits) >= limit:
                break
        return hits

    def update_payload(
        self,
        collection_name: str,
        point_id: str,
        payload_updates: dict[str, Any],
    ) -> None:
        col = self._store.get(collection_name, {})
        if point_id in col:
            vec, payload = col[point_id]
            updated = {**payload, **payload_updates}
            col[point_id] = (vec, updated)

    def delete_point(self, collection_name: str, point_id: str) -> None:
        self._store.get(collection_name, {}).pop(point_id, None)

    def delete_by_document(self, document_id: str) -> None:
        for col in self._store.values():
            to_del = [pid for pid, (_, p) in col.items() if p.get("document_id") == document_id]
            for pid in to_del:
                del col[pid]

    def delete_by_document_set(self, document_set_id: str) -> None:
        for col in self._store.values():
            to_del = [
                pid for pid, (_, p) in col.items() if p.get("document_set_id") == document_set_id
            ]
            for pid in to_del:
                del col[pid]

    def count_points(self, collection_name: str) -> int:
        return len(self._store.get(collection_name, {}))

    def _validate_dim(self, vector: list[float]) -> None:
        if len(vector) != self._vector_size:
            raise ValueError(
                f"Vector dimension {len(vector)} does not match collection size {self._vector_size}."
            )

    @staticmethod
    def _matches(
        payload: dict[str, Any],
        document_id: Optional[str],
        document_set_id: Optional[str],
        entity_type: Optional[str],
    ) -> bool:
        if document_id and payload.get("document_id") != document_id:
            return False
        if document_set_id and payload.get("document_set_id") != document_set_id:
            return False
        if entity_type and payload.get("entity_type") != entity_type:
            return False
        return True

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
        col = self._store.get(collection_name, {})
        scored: list[VectorSearchHit] = []
        for pid, (vec, payload) in col.items():
            if not self._matches(payload, document_id, document_set_id, entity_type):
                continue
            score = _cosine_similarity(query_vector, vec)
            if score_threshold is not None and score < score_threshold:
                continue
            scored.append(
                VectorSearchHit(
                    point_id=pid,
                    score=score,
                    collection=collection_name,
                    payload=dict(payload),
                )
            )
        scored.sort(key=lambda h: float(h.score or 0.0), reverse=True)
        return scored[:limit]

