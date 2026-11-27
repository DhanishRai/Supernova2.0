"""Semantic retrieval over Qdrant chunks and structured knowledge backed by EvidenceStore."""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from knowledge.evidence.evidence_store import EvidenceStore, StoredEvidenceRecord
from knowledge.qdrant.mock_store import VectorStoreProtocol
from rag.embeddings import Embedder

logger = logging.getLogger(__name__)


class RetrievedEvidenceChunk(BaseModel):
    """A retrieved original source chunk paired with similarity score."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    evidence: Any
    score: float
    matched_via: str = Field(default="chunk_vector")
    matched_entity_ids: list[str] = Field(default_factory=list)


class RetrievedStructuredKnowledge(BaseModel):
    """A structured knowledge item retrieved from Qdrant."""

    entity_id: str
    entity_type: str
    name: str
    content: str
    document_id: str
    document_set_id: str
    score: float
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Combined semantic retrieval output from Qdrant + EvidenceStore."""

    chunks: list[RetrievedEvidenceChunk] = Field(default_factory=list)
    structured_knowledge: list[RetrievedStructuredKnowledge] = Field(default_factory=list)
    seed_entity_ids: list[str] = Field(default_factory=list)


class SemanticRetriever:
    """Retrieves relevant chunks and structured knowledge from Qdrant + EvidenceStore."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStoreProtocol,
        evidence_store: EvidenceStore,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._evidence_store = evidence_store

    def retrieve(
        self,
        question: str,
        document_set_id: Optional[str] = None,
        document_id: Optional[str] = None,
        top_k: int = 6,
        score_threshold: Optional[float] = None,
    ) -> RetrievalResult:
        """Embed question, search Qdrant, and resolve original passages from EvidenceStore."""
        query_vector = self._embedder.embed_query(question)

        chunk_hits = self._vector_store.search_chunks(
            query_vector=query_vector,
            document_id=document_id,
            document_set_id=document_set_id,
            limit=top_k,
            score_threshold=score_threshold,
        )
        knowledge_hits = self._vector_store.search_knowledge(
            query_vector=query_vector,
            document_id=document_id,
            document_set_id=document_set_id,
            limit=top_k,
            score_threshold=score_threshold,
        )

        by_chunk_id: dict[str, RetrievedEvidenceChunk] = {}
        for hit in chunk_hits:
            chunk_id = str(hit.payload.get("chunk_id") or "").strip()
            if not chunk_id:
                continue
            record = self._evidence_store.get_by_chunk_id(chunk_id)
            if record is None:
                continue
            score = float(hit.score or 0.0)
            existing = by_chunk_id.get(chunk_id)
            if existing is None or score > existing.score:
                by_chunk_id[chunk_id] = RetrievedEvidenceChunk(
                    evidence=record,
                    score=score,
                    matched_via="chunk_vector",
                )

        structured: list[RetrievedStructuredKnowledge] = []
        seed_entity_ids: list[str] = []
        for hit in knowledge_hits:
            payload = hit.payload
            entity_id = str(payload.get("entity_id") or "").strip()
            if not entity_id:
                continue
            if entity_id not in seed_entity_ids:
                seed_entity_ids.append(entity_id)

            ev_chunk_ids = [str(c) for c in payload.get("evidence_chunk_ids", []) if c]
            if not ev_chunk_ids and payload.get("chunk_id"):
                ev_chunk_ids = [str(payload["chunk_id"])]

            score = float(hit.score or 0.0)
            structured.append(
                RetrievedStructuredKnowledge(
                    entity_id=entity_id,
                    entity_type=str(payload.get("entity_type") or "concept"),
                    name=str(payload.get("name") or entity_id),
                    content=str(payload.get("content") or ""),
                    document_id=str(payload.get("document_id") or ""),
                    document_set_id=str(payload.get("document_set_id") or ""),
                    score=score,
                    evidence_chunk_ids=ev_chunk_ids,
                )
            )

            for cid in ev_chunk_ids:
                record = self._evidence_store.get_by_chunk_id(cid)
                if record is None:
                    continue
                if cid not in by_chunk_id:
                    by_chunk_id[cid] = RetrievedEvidenceChunk(
                        evidence=record,
                        score=score,
                        matched_via="structured_knowledge",
                        matched_entity_ids=[entity_id],
                    )
                else:
                    if entity_id not in by_chunk_id[cid].matched_entity_ids:
                        by_chunk_id[cid].matched_entity_ids.append(entity_id)

        ordered_chunks = sorted(by_chunk_id.values(), key=lambda c: c.score, reverse=True)[:top_k]
        logger.info(
            "SemanticRetriever returned %d chunks and %d structured entities.",
            len(ordered_chunks),
            len(structured),
        )
        return RetrievalResult(
            chunks=ordered_chunks,
            structured_knowledge=structured,
            seed_entity_ids=seed_entity_ids,
        )

