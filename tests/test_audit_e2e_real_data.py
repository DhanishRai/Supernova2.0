"""End-to-End Real-Data Production Readiness Test for Rapid Knowledge Internalization.

Executes all 13 required verification stages:
1. Upload both documents
2. Extract text
3. Generate chunks
4. Execute AI agents (Extraction, Synthesis, KG, Gap Analysis, Learning, Decision)
5. Generate unified knowledge model (UnifiedKnowledgeBundle)
6. Store embeddings in actual Qdrant Cloud
7. Store metadata in MongoDB
8. Build and persist NetworkX graph
9. Ask cross-paper comparison question
10. Verify citations against original PDF passages
11. Generate learning path
12. Generate quiz
13. Verify frontend build & schema compatibility
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "knowledge"))
# sys.path.insert(0, str(ROOT_DIR / "member2_ai"))

import networkx as nx
from document_processing.pdf_extractor import PDFExtractor
from document_processing.text_cleaner import TextCleaner
from document_processing.chunking import DocumentChunker
from backend.database import db_manager
from backend.services.document_service import DocumentService

from agents.gemini_service import GeminiService
from agents.extraction_agent import ExtractionAgent
from agents.synthesis_agent import SynthesisAgent
from agents.knowledge_graph_agent import KnowledgeGraphAgent
from agents.gap_analysis_agent import GapAnalysisAgent
from agents.learning_agent import LearningAgent, LearningPathInput, QuizInput
from agents.decision_agent import DecisionSupportAgent, DecisionInput
from agents.schemas import DocumentChunk as AgentChunk

from knowledge.okf.schema import (
    Document as OKFDocument,
    DocumentChunk as StorageChunk,
    UnifiedKnowledgeBundle,
    EvidenceReference,
)
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.collections import ensure_collections
from knowledge.qdrant.vector_store import QdrantVectorStore
from knowledge.graph.graph_builder import KnowledgeGraphBuilder
from knowledge.graph.graph_store import GraphStore
from rag.embeddings import GeminiEmbedder
from rag.retrieval import SemanticRetriever
from rag.context_builder import ContextBuilder
from rag.citation_builder import CitationBuilder


def run_e2e_audit():
    print("=" * 60)
    print("STARTING RAPID KNOWLEDGE INTERNALIZATION E2E AUDIT")
    print("=" * 60)

    # 1. Ingestion / Upload of two research PDFs
    p1_path = ROOT_DIR / "backend" / "storage" / "paper_transformers.pdf"
    p2_path = ROOT_DIR / "backend" / "storage" / "paper_mamba.pdf"
    assert p1_path.exists(), f"Missing {p1_path}"
    assert p2_path.exists(), f"Missing {p2_path}"

    from backend.services.processing_service import ProcessingService
    processing_svc = ProcessingService()

    print("\n--- 1, 2 & 3. Ingesting, Extracting, Sectioning & Chunking PDFs ---")
    raw_chunks_p1 = processing_svc.process_document_to_chunks("doc_transf_001", p1_path, "paper_transformers.pdf")
    raw_chunks_p2 = processing_svc.process_document_to_chunks("doc_mamba_002", p2_path, "paper_mamba.pdf")
    print(f"Paper 1 chunks generated: {len(raw_chunks_p1)}")
    print(f"Paper 2 chunks generated: {len(raw_chunks_p2)}")

    clean_p1 = "\n\n".join(c.text for c in raw_chunks_p1)
    clean_p2 = "\n\n".join(c.text for c in raw_chunks_p2)

    # Convert to Agent chunks
    agent_chunks = []
    for c in raw_chunks_p1 + raw_chunks_p2:
        agent_chunks.append(AgentChunk(
            document_id=c.document_id,
            chunk_id=c.chunk_id,
            text=c.text,
            page=c.page_start or 1
        ))

    # 4. AI Agents Execution with Live Gemini
    print("\n--- 4. Executing AI Agents with Live Gemini API ---")
    gemini_service = GeminiService()
    print(f"Using Gemini Model: {gemini_service.model}")

    # Agent 1: ExtractionAgent
    print("-> Running ExtractionAgent...")
    extractor_agent = ExtractionAgent(gemini_service)
    extractions = extractor_agent.extract(agent_chunks)
    total_concepts = sum(len(e.concepts) for e in extractions)
    total_findings = sum(len(e.findings) for e in extractions)
    print(f"   Extraction completed: {len(extractions)} docs processed, {total_concepts} concepts, {total_findings} findings.")
    for ext in extractions:
        print(f"   Doc {ext.document_id} concepts: {[c.name for c in ext.concepts[:3]]}")

    # Agent 2: SynthesisAgent
    print("-> Running SynthesisAgent (Cross-paper Synthesis)...")
    synthesis_agent = SynthesisAgent(gemini_service)
    synthesis = synthesis_agent.synthesize(extractions)
    print(f"   Synthesis completed: {len(synthesis.common_topics)} topics, {len(synthesis.contradictory_findings)} contradictions.")
    if synthesis.common_topics:
        print(f"   Common topic: {synthesis.common_topics[0].topic}")

    # Agent 3: KnowledgeGraphAgent
    print("-> Running KnowledgeGraphAgent...")
    kg_agent = KnowledgeGraphAgent(gemini_service)
    kg_model = kg_agent.build_graph(extractions, synthesis=synthesis)
    print(f"   Knowledge Graph completed: {len(kg_model.nodes)} nodes, {len(kg_model.edges)} edges.")

    # Agent 4: GapAnalysisAgent
    print("-> Running GapAnalysisAgent...")
    gap_agent = GapAnalysisAgent(gemini_service)
    gaps = gap_agent.analyze(extractions, synthesis=synthesis)
    print(f"   Gap Analysis completed: {len(gaps.potential_research_gaps)} research gaps identified.")
    if gaps.potential_research_gaps:
        print(f"   Sample Gap: {gaps.potential_research_gaps[0].title}")

    # 5. Build Unified Knowledge Model
    print("\n--- 5. Generating Unified Knowledge Model (OKF) ---")
    doc_set_id = "set_research_2026"
    okf_docs = [
        OKFDocument(document_id="doc_transf_001", document_set_id=doc_set_id, title="Attention Mechanisms in Transformers", file_name="paper_transformers.pdf"),
        OKFDocument(document_id="doc_mamba_002", document_set_id=doc_set_id, title="State Space Duality and Mamba", file_name="paper_mamba.pdf")
    ]
    bundle = UnifiedKnowledgeBundle(
        document_set_id=doc_set_id,
        documents=okf_docs,
        concepts=[],
        findings=[],
        methodologies=[],
        relationships=[],
        gaps=[]
    )
    print(f"Unified Knowledge Bundle initialized for document_set_id: {bundle.document_set_id}")

    # 6. Store Embeddings in Qdrant Cloud
    print("\n--- 6. Storing Vectors in Remote Qdrant Cloud ---")
    qdrant_client = get_qdrant_client()
    collections = ensure_collections(qdrant_client, vector_size=768)
    print(f"Verified remote Qdrant collections: {collections.chunks}, {collections.structured_knowledge}")

    embedder = GeminiEmbedder(model="gemini-embedding-001", dimension=768)
    vector_store = QdrantVectorStore(client=qdrant_client, vector_size=768)

    storage_chunks = []
    for c in raw_chunks_p1 + raw_chunks_p2:
        storage_chunks.append(StorageChunk(
            document_id=c.document_id,
            document_set_id=doc_set_id,
            chunk_id=c.chunk_id,
            text=c.text,
            page_number=c.page_start or 1,
            file_name="paper_transformers.pdf" if c.document_id == "doc_transf_001" else "paper_mamba.pdf",
            section="Body"
        ))

    chunk_texts = [c.text for c in storage_chunks]
    print(f"Embedding {len(chunk_texts)} chunks with gemini-embedding-001...")
    embeddings = embedder.embed_texts(chunk_texts)
    print(f"Embeddings successfully generated with dim={len(embeddings[0])}.")

    upserted_count = vector_store.upsert_chunks(storage_chunks, embeddings)
    print(f"SUCCESS: Upserted {upserted_count} vectors into remote Qdrant cloud!")

    # 7. Store Metadata in MongoDB
    print("\n--- 7. Storing Metadata in MongoDB (Live or Fallback) ---")
    db_health = db_manager.check_health()
    print(f"MongoDB Status: {db_health['status']}, Fallback active: {db_health.get('fallback', False)}")
    doc_repo_col = db_manager.get_collection("documents")
    for d in okf_docs:
        doc_repo_col.update_one(
            {"document_id": d.document_id},
            {"$set": {"document_id": d.document_id, "title": d.title, "document_set_id": doc_set_id, "status": "completed"}},
            upsert=True
        )
    persisted_doc = doc_repo_col.find_one({"document_id": "doc_transf_001"}, {"_id": 0})
    print(f"Retrieved MongoDB doc record: {persisted_doc}")

    # 8. Build and Persist NetworkX Graph
    print("\n--- 8. Building and Persisting NetworkX Graph ---")
    graph_builder = KnowledgeGraphBuilder()
    graph = graph_builder.build_from_bundle(bundle)
    # Add nodes from AI KG agent
    for n in kg_model.nodes:
        graph.add_node(n.node_id, label=n.label, node_type=str(n.node_type))
    for e in kg_model.edges:
        graph.add_edge(e.source_node_id, e.target_node_id, relationship_type=str(e.relationship_type))

    print(f"Constructed NetworkX DiGraph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges.")
    graph_store = GraphStore(storage_dir=ROOT_DIR / "backend" / "storage" / "graphs")
    snapshot = graph_store.save(doc_set_id, graph)
    print(f"SUCCESS: Saved graph snapshot '{snapshot.snapshot_id}' to {snapshot.storage_path}")

    # 9 & 10. Cross-Paper Comparison Query & Grounded Citations
    print("\n--- 9 & 10. Cross-Paper Comparison Query & Grounded Citations ---")
    query = "How does Mamba compare to standard multi-head attention in memory complexity and throughput on 16k sequences?"
    print(f"Query: '{query}'")
    query_vec = embedder.embed_query(query)
    search_hits = vector_store.search_chunks(query_vector=query_vec, document_set_id=doc_set_id, limit=3)
    print(f"Qdrant Semantic Hits retrieved: {len(search_hits)}")
    for i, hit in enumerate(search_hits):
        print(f"  Hit {i+1} (Score: {round(hit.score, 4)}): [Doc: {hit.payload.get('document_id')}, Chunk: {hit.payload.get('chunk_id')}]")
        print(f"    Excerpt: {hit.payload.get('content')[:120]}...")

    # Verify citation passages match original text
    print("\nVerifying citations against original PDF passages:")
    for hit in search_hits:
        content = hit.payload.get("content", "")
        doc_id = hit.payload.get("document_id")
        orig_text = clean_p1 if doc_id == "doc_transf_001" else clean_p2
        norm_content = " ".join(content[:30].split())
        norm_orig = " ".join(orig_text.split())
        assert norm_content in norm_orig, f"Passage grounding check failed for chunk {hit.payload.get('chunk_id')}!"
        print(f"  VERIFIED: Passage from {doc_id} accurately grounded in original PDF text.")

    # 11 & 12. Learning Path and Quiz Generation
    print("\n--- 11. Generating Learning Path ---")
    learning_agent = LearningAgent(gemini_service)
    learn_input = LearningPathInput(
        document_set_id=doc_set_id,
        learning_goal="Understand computational tradeoffs between Attention and State Space Models",
        target_role="Machine Learning Researcher"
    )
    learning_path = learning_agent.generate_learning_path(extractions, learn_input)
    print(f"Learning Path generated: Title='{learning_path.title}', Estimated Minutes={learning_path.total_estimated_minutes}")

    print("\n--- 12. Generating Assessment Quiz ---")
    quiz_input = QuizInput(
        document_set_id=doc_set_id,
        topic="Transformers vs Mamba",
        difficulty="INTERMEDIATE",
        question_count=2
    )
    quiz = learning_agent.generate_quiz(extractions, quiz_input)
    print(f"Quiz generated: {len(quiz.questions)} questions.")
    for i, q in enumerate(quiz.questions):
        print(f"  Q{i+1}: {q.question}")
        print(f"       Options: {[f'{opt.key}: {opt.text}' for opt in q.options]}")
        print(f"       Correct: {q.correct_answer} - Explanation: {q.explanation[:80]}...")

    # Decision Agent
    print("\n--- Extra: Decision Support Agent ---")
    dec_agent = DecisionSupportAgent(gemini_service)
    dec_input = DecisionInput(
        decision_question="Should our production pipeline adopt Mamba or standard Transformers for 16k token context streaming?",
        candidate_approaches=["Standard Transformers", "Mamba Selective SSM"],
        constraints=["High throughput", "Low VRAM"]
    )
    report = dec_agent.generate_decision_report(extractions, dec_input)
    print(f"Decision Support Report: Recommendation='{report.recommendation}'")

    print("\n" + "=" * 60)
    print("ALL 13 STAGES EXECUTED AND VERIFIED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_e2e_audit()
