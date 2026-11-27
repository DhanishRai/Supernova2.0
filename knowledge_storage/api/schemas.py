"""FastAPI request and response schemas for Member 3 Knowledge & RAG endpoints."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from knowledge.evidence.evidence_store import StoredEvidenceRecord
from knowledge.mongo.models import DocumentMetadataRecord, GraphSnapshotRecord
from knowledge.okf.schema import (
    Document,
    Member2ExtractionOutput,
    UnifiedKnowledgeBundle,
    ValidationResult,
)
from rag.citation_builder import VerifiedCitation
from rag.graph_retrieval import GraphContext
from rag.retrieval import RetrievedEvidenceChunk, RetrievedStructuredKnowledge


class StoreKnowledgeRequest(BaseModel):
    """Store request accepting either a pre-built UnifiedKnowledgeBundle or raw Member 1+2 inputs."""

    bundle: Optional[UnifiedKnowledgeBundle] = None
    document_set_id: Optional[str] = None
    documents: list[Document] = Field(default_factory=list)
    extractions: list[Member2ExtractionOutput] = Field(default_factory=list)
    strict_evidence: bool = False


class StoreKnowledgeResponse(BaseModel):
    """Response returned after storing OKF knowledge, vectors, graph, and metadata."""

    document_set_id: str
    document_ids: list[str]
    validation: ValidationResult
    chunks_indexed: int
    entities_indexed: int
    evidence_records_stored: int
    graph_nodes: int
    graph_edges: int
    snapshot: GraphSnapshotRecord


class KnowledgeQueryRequest(BaseModel):
    """Grounded RAG query request."""

    question: Optional[str] = Field(default=None)
    query: Optional[str] = Field(default=None)
    document_set_id: Optional[str] = None
    document_id: Optional[str] = None
    top_k: int = Field(default=6, ge=1, le=25)
    graph_hops: int = Field(default=1, ge=0, le=3)
    include_graph: bool = True
    score_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    def model_post_init(self, __context: Any) -> None:
        if not self.question and self.query:
            self.question = self.query
        elif not self.query and self.question:
            self.query = self.question
        if not self.question:
            raise ValueError("Either 'question' or 'query' must be provided.")


class KnowledgeQueryResponse(BaseModel):
    """Grounded RAG response with verified citations and supporting evidence."""

    question: str
    document_set_id: Optional[str] = None
    answer: str
    grounded: bool
    insufficient_evidence: bool
    model_used: str
    citations: list[VerifiedCitation] = Field(default_factory=list)
    sources: list[Any] = Field(default_factory=list)
    rejected_citation_markers: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedEvidenceChunk] = Field(default_factory=list)
    structured_knowledge: list[RetrievedStructuredKnowledge] = Field(default_factory=list)
    graph_context: Optional[GraphContext] = None


class KnowledgeRetrieveRequest(BaseModel):
    """Retrieval-only request reusable by Knowledge Assistant and Decision Support Agent."""

    question: str = Field(..., min_length=1)
    document_set_id: Optional[str] = None
    document_id: Optional[str] = None
    top_k: int = Field(default=6, ge=1, le=25)
    graph_hops: int = Field(default=1, ge=0, le=3)
    include_graph: bool = True
    score_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class KnowledgeRetrieveResponse(BaseModel):
    """Structured retrieval payload for downstream agents."""

    question: str
    document_set_id: Optional[str] = None
    has_evidence: bool
    grounded_context: str
    retrieved_chunks: list[RetrievedEvidenceChunk] = Field(default_factory=list)
    structured_knowledge: list[RetrievedStructuredKnowledge] = Field(default_factory=list)
    graph_context: Optional[GraphContext] = None
    citations: list[VerifiedCitation] = Field(default_factory=list)


class ReactFlowGraphResponse(BaseModel):
    """React Flow-compatible graph payload consumed by Member 4."""

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentDetailsResponse(BaseModel):
    """Document metadata and preserved evidence chunks."""

    document: DocumentMetadataRecord
    evidence_chunks: list[StoredEvidenceRecord] = Field(default_factory=list)


class GraphUpdateRequest(BaseModel):
    """Incremental graph update request for a document_set_id."""

    document_set_id: str = Field(..., min_length=1)
    bundle: Optional[UnifiedKnowledgeBundle] = None
    documents: list[Document] = Field(default_factory=list)
    extractions: list[Member2ExtractionOutput] = Field(default_factory=list)
    strict_evidence: bool = False


class GraphUpdateResponse(BaseModel):
    """Summary returned after updating a knowledge graph."""

    document_set_id: str
    graph_nodes: int
    graph_edges: int
    snapshot: GraphSnapshotRecord
    react_flow: ReactFlowGraphResponse

