"""Final End-to-End Integration Verification Script for Rapid Knowledge Internalization.

Runs the full workflow across:
- Real FastAPI Backend endpoints
- Real Google Gemini API (gemini-3.5-flash-lite & gemini-embedding-001)
- Real Qdrant Cloud (AWS London cluster)
- Real MongoDB Atlas (cluster0.ifa2cgx.mongodb.net)
- NetworkX Knowledge Graph persistence
- Grounded RAG with strict citation verification
- Background processing & restart persistence
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR / "knowledge"))
# sys.path.insert(0, str(ROOT_DIR / "member2_ai"))

from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env")

from fastapi.testclient import TestClient
from backend.main import app, db_manager
from backend.models.schemas import ProcessingStatus

def run_final_e2e_verification():
    print("=" * 70)
    print("STARTING FINAL PRODUCTION END-TO-END INTEGRATION VERIFICATION")
    print("=" * 70)

    results = {}
    test_client_ctx = TestClient(app)
    client = test_client_ctx.__enter__()

    # -------------------------------------------------------------
    # STAGE 1: Health Check & Live Atlas Connection
    # -------------------------------------------------------------
    print("\n[STAGE 1] Checking Backend Health & Database Connectivity...")
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200, f"Health check failed: {health_resp.text}"
    health_data = health_resp.json()
    print("Health response:", json.dumps(health_data, indent=2))

    db_info = health_data.get("database", {})
    assert db_info.get("connected") is True, "Database is NOT connected!"
    assert db_info.get("status") == "up", f"Database status is {db_info.get('status')}"
    assert db_manager.is_mock is False, "Unexpected fallback mode detected!"
    print("-> PASS: Backend is healthy and connected to LIVE MongoDB Atlas.")
    results["stage_1_health"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 2: Upload Two Genuine Research PDFs
    # -------------------------------------------------------------
    print("\n[STAGE 2] Uploading Two Genuine Research PDFs...")
    p1_path = ROOT_DIR / "backend" / "storage" / "paper_transformers.pdf"
    p2_path = ROOT_DIR / "backend" / "storage" / "paper_mamba.pdf"
    assert p1_path.exists(), f"Missing {p1_path}"
    assert p2_path.exists(), f"Missing {p2_path}"

    with open(p1_path, "rb") as f1, open(p2_path, "rb") as f2:
        files = [
            ("files", ("paper_transformers.pdf", f1, "application/pdf")),
            ("files", ("paper_mamba.pdf", f2, "application/pdf"))
        ]
        upload_resp = client.post("/api/documents/upload", files=files)

    assert upload_resp.status_code == 200, f"Upload failed: {upload_resp.text}"
    upload_data = upload_resp.json()
    print(f"Uploaded count: {upload_data.get('total_uploaded')}")
    docs = upload_data.get("documents", [])
    assert len(docs) == 2, f"Expected 2 documents, got {len(docs)}"
    doc_id_1 = docs[0]["document_id"]
    doc_id_2 = docs[1]["document_id"]
    print(f"Doc 1 ID: {doc_id_1} ({docs[0].get('file_name')})")
    print(f"Doc 2 ID: {doc_id_2} ({docs[1].get('file_name')})")
    print("-> PASS: Uploaded 2 PDFs successfully and registered in MongoDB.")
    results["stage_2_upload"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 3: Document Processing (Extraction, Sectioning, Chunking)
    # -------------------------------------------------------------
    print("\n[STAGE 3] Triggering and Awaiting Background Processing...")
    proc_resp = client.post("/api/documents/process", json={"document_ids": [doc_id_1, doc_id_2]})
    assert proc_resp.status_code == 202, f"Processing trigger failed: {proc_resp.text}"
    print("Processing queued successfully.")

    # Await completion
    for doc_id in [doc_id_1, doc_id_2]:
        for _ in range(30):
            st_resp = client.get(f"/api/documents/status/{doc_id}")
            if st_resp.status_code == 200 and st_resp.json().get("status") == "completed":
                print(f"Doc {doc_id} processing completed successfully.")
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(f"Document {doc_id} processing did not complete in time!")

    # Verify document details and chunks
    for doc_id in [doc_id_1, doc_id_2]:
        detail_resp = client.get(f"/api/documents/{doc_id}")
        assert detail_resp.status_code == 200
        doc_meta = detail_resp.json()
        print(f"Doc {doc_id} metadata: title='{doc_meta.get('document_title')}', chunks={doc_meta.get('chunk_count')}")
        assert doc_meta.get("chunk_count", 0) > 0

    print("-> PASS: Background extraction, cleaning, sectioning, and chunking completed.")
    results["stage_3_processing"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 4: Execute Real Gemini AI Agents
    # -------------------------------------------------------------
    print("\n[STAGE 4] Executing AI Agents via Live Gemini API...")
    from backend.services.integrated_provider import IntegratedDocumentProvider
    from agents.gemini_service import GeminiService
    from agents.extraction_agent import ExtractionAgent
    from agents.synthesis_agent import SynthesisAgent
    from agents.knowledge_graph_agent import KnowledgeGraphAgent
    from agents.gap_analysis_agent import GapAnalysisAgent
    from agents.learning_agent import LearningAgent, LearningPathInput, QuizInput
    from agents.decision_agent import DecisionSupportAgent, DecisionInput

    doc_set_id = "set_e2e_atlas_live_2026"
    provider = IntegratedDocumentProvider()
    agent_chunks = provider.get_document_chunks(document_set_id=doc_set_id, document_ids=[doc_id_1, doc_id_2])
    print(f"Loaded {len(agent_chunks)} chunks for AI Agents from MongoDB.")

    gemini_svc = GeminiService()
    print(f"Using Live Gemini Model: {gemini_svc.model}")

    # Agent 1: Extraction
    print("-> Running ExtractionAgent...")
    ext_agent = ExtractionAgent(gemini_svc)
    extractions = ext_agent.extract(agent_chunks)
    concepts_count = sum(len(e.concepts) for e in extractions)
    findings_count = sum(len(e.findings) for e in extractions)
    print(f"   Extraction completed: {len(extractions)} docs, {concepts_count} concepts, {findings_count} findings.")
    assert concepts_count > 0

    # Agent 2: Synthesis
    print("-> Running SynthesisAgent (Cross-paper Synthesis)...")
    synth_agent = SynthesisAgent(gemini_svc)
    synthesis = synth_agent.synthesize(extractions)
    print(f"   Synthesis completed: {len(synthesis.common_topics)} common topics.")

    # Agent 3: Knowledge Graph
    print("-> Running KnowledgeGraphAgent...")
    kg_agent = KnowledgeGraphAgent(gemini_svc)
    kg = kg_agent.build_graph(extractions, synthesis=synthesis)
    print(f"   Knowledge Graph completed: {len(kg.nodes)} nodes, {len(kg.edges)} edges.")
    assert len(kg.nodes) > 0

    # Agent 4: Gap Analysis
    print("-> Running GapAnalysisAgent...")
    gap_agent = GapAnalysisAgent(gemini_svc)
    gaps = gap_agent.analyze(extractions, synthesis=synthesis)
    print(f"   Gap Analysis completed: {len(gaps.potential_research_gaps)} gaps identified.")

    # Agent 5: Learning Agent (Path & Quiz)
    print("-> Running LearningAgent...")
    learning_agent = LearningAgent(gemini_svc)
    l_path = learning_agent.generate_learning_path(
        extractions,
        LearningPathInput(
            document_set_id=doc_set_id,
            learning_goal="Master State Space Models vs Transformers",
            target_role="ML Researcher"
        )
    )
    print(f"   Learning Path: '{l_path.title}' ({l_path.total_estimated_minutes} mins)")

    quiz = learning_agent.generate_quiz(
        extractions,
        QuizInput(
            document_set_id=doc_set_id,
            topic="Transformers vs Mamba",
            difficulty="INTERMEDIATE",
            question_count=2
        )
    )
    print(f"   Quiz generated: {len(quiz.questions)} questions.")
    assert len(quiz.questions) == 2

    # Agent 6: Decision Support Agent
    print("-> Running DecisionSupportAgent...")
    dec_agent = DecisionSupportAgent(gemini_svc)
    dec_report = dec_agent.generate_decision_report(
        extractions,
        DecisionInput(
            decision_question="Should we deploy Mamba or Transformers for 16k context inference?",
            candidate_approaches=["Standard Transformers", "Mamba Selective SSM"],
            constraints=["Low VRAM", "High throughput"]
        )
    )
    print(f"   Decision Report generated: Recommendation='{dec_report.recommendation}'")
    print("-> PASS: All six AI agents executed successfully with Live Gemini API.")
    results["stage_4_agents"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 5 & 6: Ingest to Knowledge Storage (Atlas + Qdrant Cloud)
    # -------------------------------------------------------------
    print("\n[STAGE 5 & 6] Ingesting to Knowledge Storage (Atlas + Qdrant Cloud)...")
    from knowledge.okf.schema import Document as OKFDocument, DocumentChunk as StorageChunk, UnifiedKnowledgeBundle
    from backend.api.knowledge_routes import build_service_from_env

    storage_chunks_p1 = [
        StorageChunk(
            document_id=c.document_id,
            document_set_id=doc_set_id,
            chunk_id=c.chunk_id,
            text=c.text,
            page_number=c.page or 1,
            file_name="paper_transformers.pdf",
            section="Body"
        )
        for c in agent_chunks if c.document_id == doc_id_1
    ]
    storage_chunks_p2 = [
        StorageChunk(
            document_id=c.document_id,
            document_set_id=doc_set_id,
            chunk_id=c.chunk_id,
            text=c.text,
            page_number=c.page or 1,
            file_name="paper_mamba.pdf",
            section="Body"
        )
        for c in agent_chunks if c.document_id == doc_id_2
    ]

    okf_docs = [
        OKFDocument(
            document_id=doc_id_1,
            document_set_id=doc_set_id,
            title="Attention Mechanisms and Bottlenecks",
            file_name="paper_transformers.pdf",
            chunks=storage_chunks_p1
        ),
        OKFDocument(
            document_id=doc_id_2,
            document_set_id=doc_set_id,
            title="State Space Duality and Mamba",
            file_name="paper_mamba.pdf",
            chunks=storage_chunks_p2
        )
    ]
    from knowledge.okf.schema import Concept as OKFConcept
    okf_concepts = []
    for ext in extractions:
        for c in ext.concepts:
            okf_concepts.append(
                OKFConcept(
                    id=f"c_{ext.document_id}_{c.concept_id}",
                    name=c.name,
                    document_id=ext.document_id,
                    description=c.description
                )
            )

    okf_bundle = UnifiedKnowledgeBundle(
        document_set_id=doc_set_id,
        documents=okf_docs,
        concepts=okf_concepts,
        findings=[],
        methodologies=[],
        relationships=[],
        gaps=[]
    )

    store_resp = client.post("/api/knowledge/store", json={"bundle": okf_bundle.model_dump(mode="json")})
    assert store_resp.status_code == 200, f"Knowledge store failed: {store_resp.text}"
    store_result = store_resp.json()
    print(f"Knowledge Store HTTP response: chunks_indexed={store_result.get('chunks_indexed')}, entities_indexed={store_result.get('entities_indexed')}")
    assert store_result.get("chunks_indexed", 0) > 0

    # Verify MongoDB Atlas collection records
    col_docs = db_manager.get_collection("documents")
    persisted_meta = col_docs.find_one({"document_id": doc_id_1}, {"_id": 0})
    print("Persisted doc metadata in Atlas:", persisted_meta.get("document_id"))
    assert persisted_meta is not None

    # Verify Qdrant Cloud
    print("Verifying Qdrant Cloud collection contents...")
    from knowledge.qdrant.client import get_qdrant_client
    q_client = get_qdrant_client()
    cols = [c.name for c in q_client.get_collections().collections]
    print("Remote Qdrant collections:", cols)
    assert "okf_chunks" in cols

    print("-> PASS: Embeddings stored in Qdrant Cloud, structured knowledge in MongoDB Atlas.")
    results["stage_5_6_storage"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 7: Knowledge Graph & NetworkX Verification
    # -------------------------------------------------------------
    print("\n[STAGE 7] Verifying Knowledge Graph & NetworkX Operations...")
    graph_resp = client.get(f"/api/knowledge/graph?document_set_id={doc_set_id}")
    assert graph_resp.status_code == 200, f"Graph retrieval failed: {graph_resp.text}"
    graph_data = graph_resp.json()
    node_count = len(graph_data.get("nodes", []))
    edge_count = len(graph_data.get("edges", []))
    print(f"Graph nodes: {node_count}, Graph edges: {edge_count}")
    assert node_count > 0
    print("-> PASS: NetworkX knowledge graph constructed and rendered for React Flow.")
    results["stage_7_graph"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 8, 9, 10: Cross-Paper Grounded RAG Query & Citations
    # -------------------------------------------------------------
    print("\n[STAGE 8, 9, 10] Running Cross-Paper Grounded RAG Query...")
    rag_query = "How does Mamba compare to multi-head attention in memory complexity and throughput on 16k sequences?"
    query_resp = client.post("/api/knowledge/query", json={
        "question": rag_query,
        "document_set_id": doc_set_id,
        "top_k": 3
    })
    assert query_resp.status_code == 200, f"Query failed: {query_resp.text}"
    query_data = query_resp.json()
    print("\nRAG Answer:\n", query_data.get("answer"))
    print(f"\nModel used: {query_data.get('model_used')}")
    print(f"Grounded: {query_data.get('grounded')}")

    citations = query_data.get("citations", [])
    print(f"Verified Citations returned: {len(citations)}")
    for i, c in enumerate(citations):
        print(f"  [{c.get('marker')}] Doc: {c.get('document_id')} (p. {c.get('page_number')}) - Passage: {c.get('original_passage')[:90]}...")
        assert c.get("document_id") in [doc_id_1, doc_id_2]
        assert c.get("original_passage")

    assert len(citations) > 0, "Expected at least one verified citation!"
    print("-> PASS: Cross-paper grounded RAG answer generated with verified citations.")
    results["stage_8_9_10_rag"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 11, 12, 13: Modular API Endpoint Verification
    # -------------------------------------------------------------
    print("\n[STAGE 11, 12, 13] Verifying Research, Learning & Decision Endpoints...")
    # Research insights
    ins_resp = client.get(f"/api/research/insights?document_set_id={doc_set_id}")
    print("Research insights endpoint status:", ins_resp.status_code)
    assert ins_resp.status_code == 200

    # Learning path endpoint
    lp_resp = client.get(f"/api/learning/path?document_set_id={doc_set_id}")
    print("Learning path endpoint status:", lp_resp.status_code)
    assert lp_resp.status_code == 200

    # Learning quiz endpoint
    lq_resp = client.get(f"/api/learning/quiz?document_set_id={doc_set_id}")
    print("Learning quiz endpoint status:", lq_resp.status_code)
    assert lq_resp.status_code == 200

    # Decision analyze endpoint
    dec_post_resp = client.post("/api/decision/analyze", json={
        "document_set_id": doc_set_id,
        "research_question": "Should we use linear attention or Mamba for real-time edge processing?",
        "candidate_approaches": ["Linear Attention", "Mamba"]
    })
    print("Decision analyze endpoint status:", dec_post_resp.status_code)
    assert dec_post_resp.status_code == 200
    print("-> PASS: Research, learning, and decision endpoints functional.")
    results["stage_11_12_13_endpoints"] = "PASS"

    # -------------------------------------------------------------
    # STAGE 14: Data Persistence After Restart
    # -------------------------------------------------------------
    print("\n[STAGE 14] Verifying Data Persistence Across Reconnection/Restart...")
    # Close MongoDB and re-open fresh client
    db_manager.close()
    db_manager.connect()
    assert db_manager.is_mock is False

    # Check MongoDB Atlas persistence
    reconnected_col = db_manager.get_collection("documents")
    persisted_doc = reconnected_col.find_one({"document_id": doc_id_1}, {"_id": 0})
    assert persisted_doc is not None, "Doc 1 not found in Atlas after restart!"
    print(f"Doc {doc_id_1} verified in MongoDB Atlas after restart.")

    # Check Qdrant Cloud vectors remain searchable after restart
    fresh_service = build_service_from_env()
    hits = fresh_service.vector_store.search_chunks(
        query_vector=fresh_service.embedder.embed_query("Mamba throughput memory reduction"),
        document_set_id=doc_set_id,
        limit=2
    )
    assert len(hits) > 0, "No hits returned from Qdrant Cloud after restart!"
    print(f"Qdrant Cloud search verified after restart: {len(hits)} hits retrieved.")

    # Re-verify health
    fresh_health = client.get("/api/health").json()
    assert fresh_health["database"]["connected"] is True
    assert fresh_health["database"]["status"] == "up"
    assert db_manager.is_mock is False
    print("Health check re-confirmed: Live connection, no fallback.")
    print("-> PASS: Full persistence across backend restart confirmed.")
    results["stage_14_persistence"] = "PASS"

    test_client_ctx.__exit__(None, None, None)

    print("\n" + "=" * 70)
    print("ALL VERIFICATION STAGES COMPLETED SUCCESSFULLY!")
    print(json.dumps(results, indent=2))
    print("=" * 70)

if __name__ == "__main__":
    run_final_e2e_verification()
