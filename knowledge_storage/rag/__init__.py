"""Grounded RAG pipeline modules."""

from rag.citation_builder import (
    CitationBuilder,
    CitationResult,
    GroundedAnswerGenerator,
    VerifiedCitation,
)
from rag.context_builder import BuiltContext, ContextBuilder, EvidenceSlot
from rag.embeddings import (
    Embedder,
    EmbeddingError,
    GeminiEmbedder,
    MockEmbedder,
    embed_document_chunks,
    embed_knowledge_bundle,
    get_embedder,
)
from rag.graph_retrieval import GraphContext, GraphEdgeContext, GraphNodeContext, GraphRetriever
from rag.retrieval import (
    RetrievalResult,
    RetrievedEvidenceChunk,
    RetrievedStructuredKnowledge,
    SemanticRetriever,
)

__all__ = [
    "BuiltContext",
    "CitationBuilder",
    "CitationResult",
    "ContextBuilder",
    "Embedder",
    "EmbeddingError",
    "EvidenceSlot",
    "GeminiEmbedder",
    "GraphContext",
    "GraphEdgeContext",
    "GraphNodeContext",
    "GraphRetriever",
    "GroundedAnswerGenerator",
    "MockEmbedder",
    "RetrievalResult",
    "RetrievedEvidenceChunk",
    "RetrievedStructuredKnowledge",
    "SemanticRetriever",
    "VerifiedCitation",
    "embed_document_chunks",
    "embed_knowledge_bundle",
    "get_embedder",
]
