"""End-to-end mock research dataset with 3 papers for Member 3 integration demo."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import mongomock

from api.routes import KnowledgeRAGService
from api.schemas import (
    KnowledgeQueryRequest,
    KnowledgeRetrieveRequest,
    StoreKnowledgeRequest,
)
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_store import GraphStore
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import QdrantVectorStore
from rag.citation_builder import GroundedAnswerGenerator
from rag.embeddings import MockEmbedder


def build_three_paper_dataset() -> tuple[str, list[Document], list[Member2ExtractionOutput]]:
    """Create a realistic 3-paper research dataset under one document_set_id."""
    doc_set_id = "set_rapid_knowledge_2026"

    documents = [
        Document(
            document_id="paper_rag_2020",
            document_set_id=doc_set_id,
            file_name="lewis_2020_rag.pdf",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            authors=["Patrick Lewis", "Ethan Perez"],
            year=2020,
            total_pages=19,
            chunks=[
                DocumentChunk(
                    document_id="paper_rag_2020",
                    document_set_id=doc_set_id,
                    chunk_id="p1_c1",
                    text=(
                        "Parametric language models hallucinate factual details when their internal "
                        "weights are queried without external retrieval."
                    ),
                    page_number=1,
                    file_name="lewis_2020_rag.pdf",
                    section="1. Introduction",
                ),
                DocumentChunk(
                    document_id="paper_rag_2020",
                    document_set_id=doc_set_id,
                    chunk_id="p1_c2",
                    text=(
                        "Dense Passage Retrieval (DPR) paired with a seq2seq generator grounds "
                        "answers in retrieved Wikipedia passages."
                    ),
                    page_number=3,
                    file_name="lewis_2020_rag.pdf",
                    section="2. Methodology",
                ),
            ],
        ),
        Document(
            document_id="paper_graphrag_2024",
            document_set_id=doc_set_id,
            file_name="edge_2024_graphrag.pdf",
            title="From Local to Global: A Graph RAG Approach",
            authors=["Darren Edge", "Ha Trinh"],
            year=2024,
            total_pages=15,
            chunks=[
                DocumentChunk(
                    document_id="paper_graphrag_2024",
                    document_set_id=doc_set_id,
                    chunk_id="p2_c1",
                    text=(
                        "Flat vector similarity search struggles with multi-hop synthesis across "
                        "multiple research papers."
                    ),
                    page_number=2,
                    file_name="edge_2024_graphrag.pdf",
                    section="1. Problem Statement",
                ),
                DocumentChunk(
                    document_id="paper_graphrag_2024",
                    document_set_id=doc_set_id,
                    chunk_id="p2_c2",
                    text=(
                        "Graph RAG constructs an entity-relationship graph to connect findings "
                        "and methodologies across documents."
                    ),
                    page_number=5,
                    file_name="edge_2024_graphrag.pdf",
                    section="3. Graph Architecture",
                ),
            ],
        ),
        Document(
            document_id="paper_eval_2025",
            document_set_id=doc_set_id,
            file_name="zhang_2025_citation_eval.pdf",
            title="Verifiable Citations in Scientific Knowledge Assistants",
            authors=["Wei Zhang", "Elena Rostova"],
            year=2025,
            total_pages=12,
            chunks=[
                DocumentChunk(
                    document_id="paper_eval_2025",
                    document_set_id=doc_set_id,
                    chunk_id="p3_c1",
                    text=(
                        "Citation verification pipelines must reject fabricated markers and bind "
                        "every claim to exact page numbers and original passages."
                    ),
                    page_number=4,
                    file_name="zhang_2025_citation_eval.pdf",
                    section="3. Citation Grounding",
                ),
                DocumentChunk(
                    document_id="paper_eval_2025",
                    document_set_id=doc_set_id,
                    chunk_id="p3_c2",
                    text=(
                        "A key open research gap is automated cross-paper contradiction detection "
                        "and real-time incremental graph updating."
                    ),
                    page_number=9,
                    file_name="zhang_2025_citation_eval.pdf",
                    section="6. Future Work",
                ),
            ],
        ),
    ]

    extractions = [
        Member2ExtractionOutput(
            document_id="paper_rag_2020",
            concepts=[
                {
                    "name": "Dense Passage Retrieval",
                    "description": "Bi-encoder vector retrieval for grounding generation.",
                    "evidence_references": ["p1_c2"],
                }
            ],
            research_problems=[
                {
                    "name": "Parametric Hallucinations",
                    "description": "LLMs fabricate facts when queried without external evidence.",
                    "evidence_references": ["p1_c1"],
                }
            ],
            methodologies=[
                {
                    "name": "RAG Seq2Seq Fine-tuning",
                    "description": "Combining parametric memory with non-parametric vector index.",
                    "evidence_references": ["p1_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Dense Passage Retrieval",
                    "target": "Parametric Hallucinations",
                    "relationship_type": "MITIGATES",
                    "evidence_references": ["p1_c1", "p1_c2"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="paper_graphrag_2024",
            concepts=[
                {
                    "name": "Graph RAG",
                    "description": "Entity-relationship graph traversal combined with vector search.",
                    "evidence_references": ["p2_c2"],
                }
            ],
            limitations=[
                {
                    "name": "Flat Vector Multi-hop Limit",
                    "description": "Vector similarity alone misses cross-paper structural links.",
                    "evidence_references": ["p2_c1"],
                }
            ],
            findings=[
                {
                    "name": "Cross-Document Graph Synthesis",
                    "description": "Entity graphs link methodologies and findings across papers.",
                    "evidence_references": ["p2_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Graph RAG",
                    "target": "Flat Vector Multi-hop Limit",
                    "relationship_type": "OVERCOMES",
                    "evidence_references": ["p2_c1", "p2_c2"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="paper_eval_2025",
            objectives=[
                {
                    "name": "Strict Citation Verification",
                    "description": "Bind every factual claim to exact page numbers and passages.",
                    "evidence_references": ["p3_c1"],
                }
            ],
            findings=[
                {
                    "name": "Zero Fabricated Citations",
                    "description": "Post-generation marker verification eliminates invented sources.",
                    "evidence_references": ["p3_c1"],
                }
            ],
            research_gaps=[
                {
                    "name": "Cross-Paper Contradiction Detection",
                    "description": "Automated detection of conflicting findings and incremental graph updates.",
                    "evidence_references": ["p3_c2"],
                }
            ],
            relationships=[
                {
                    "source": "Strict Citation Verification",
                    "target": "Zero Fabricated Citations",
                    "relationship_type": "ACHIEVES",
                    "evidence_references": ["p3_c1"],
                }
            ],
        ),
    ]
    return doc_set_id, documents, extractions


def run_three_paper_demo() -> None:
    """Execute the full 3-paper ingestion, graph, retrieval, and QA workflow."""
    doc_set_id, documents, extractions = build_three_paper_dataset()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        embedder = MockEmbedder(dimension=768)
        service = KnowledgeRAGService(
            vector_store=QdrantVectorStore(client=get_qdrant_client(in_memory=True), vector_size=768),
            evidence_store=EvidenceStore(storage_dir=tmp / "evidence"),
            graph_store=GraphStore(storage_dir=tmp / "graphs"),
            mongo_db=mongomock.MongoClient()["demo_db"],
            embedder=embedder,
            answer_generator=GroundedAnswerGenerator(mock_mode=True),
        )

        store_res = service.store(
            StoreKnowledgeRequest(
                document_set_id=doc_set_id,
                documents=documents,
                extractions=extractions,
                strict_evidence=True,
            )
        )
        print("Stored 3-paper bundle:", store_res.model_dump_json(indent=2))

        qa_res = service.query(
            KnowledgeQueryRequest(
                question="How does Graph RAG overcome flat vector limitations and verify citations?",
                document_set_id=doc_set_id,
                top_k=5,
                graph_hops=1,
            )
        )
        print("\nGrounded Answer:\n", qa_res.answer)
        print("\nCitations:", json.dumps([c.model_dump() for c in qa_res.citations], indent=2))

        gap_res = service.retrieve(
            KnowledgeRetrieveRequest(
                question="What research gaps exist in cross-paper contradiction detection?",
                document_set_id=doc_set_id,
                top_k=3,
            )
        )
        print("\nRetrieved Research Gaps:", [sk.name for sk in gap_res.structured_knowledge])


if __name__ == "__main__":
    run_three_paper_demo()

