"""Master End-to-End Integration Tests for Rapid Knowledge Internalization.

Verifies all integrated modules:
1. FastAPI Core & Health Endpoints
2. Member 1: Document Upload (single & multi), Ingestion, Processing & Chunks
3. Member 2: Research Agents, Synthesis, Learning Paths, Quizzes & Decisions
4. Member 3: OKF Knowledge Bundle Storage, Qdrant Vectors, NetworkX Graph & Grounded RAG
5. Evaluation Metrics: Understanding, Decision Quality & Cognitive Load
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import mongomock
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import DatabaseManager
from backend.main import create_app
from backend.services.document_service import DocumentService
from backend.services.integrated_provider import IntegratedDocumentProvider
from backend.services.processing_service import ProcessingService
from evaluation.cognitive_load import CognitiveLoadEvaluator, CognitiveLoadReductionMetrics
from evaluation.decision_quality import DecisionQualityEvaluator, DecisionQualityReport
from evaluation.understanding import UnderstandingEvaluator, UnderstandingScore
from knowledge_storage.api.routes import KnowledgeRAGService
from knowledge_storage.knowledge.evidence.evidence_store import EvidenceStore
from knowledge_storage.knowledge.graph.graph_store import GraphStore
from knowledge_storage.knowledge.mongo.repositories import GraphSnapshotRepository
from knowledge_storage.knowledge.qdrant.client import get_qdrant_client
from knowledge_storage.knowledge.qdrant.vector_store import QdrantVectorStore
from member2_ai.agents.decision_agent import DecisionReport, Recommendation
from member2_ai.agents.learning_agent import (
    LearningPath,
    LearningStep,
    Quiz,
    QuizDifficulty,
    QuizOption,
    QuizQuestion,
)
from member2_ai.agents.schemas import (
    DocumentChunk as AgentDocumentChunk,
    ExtractedKnowledge,
    Finding,
    Methodology,
    SourceReference,
)
from member2_ai.api.dependencies import AgentRuntime
from member2_ai.orchestrator.state import ProcessingStatus, WorkflowResult
from rag.citation_builder import GroundedAnswerGenerator
from rag.embeddings import MockEmbedder
from backend.api.document_routes import get_app_settings, get_database_manager


def _make_sample_pdf(title: str, text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), f"{title}\n\n{text}", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class MockWorkflow:
    def run(self, chunks):
        from member2_ai.agents.schemas import (
            CommonTopic,
            ExtractedKnowledge,
            Finding,
            GapAnalysis,
            GraphNode,
            KnowledgeGraph,
            NodeType,
            PotentialResearchGap,
            ResearchSynthesis,
        )

        return WorkflowResult(
            extracted_knowledge=[
                ExtractedKnowledge(
                    document_id="doc_test_1",
                    research_problem="Optimization of distributed knowledge systems",
                    findings=[
                        Finding(
                            finding_id="f1",
                            statement="Vector retrieval accuracy improved with section-aware chunking.",
                            evidence="Section chunking showed 24% higher recall.",
                            source_document_id="doc_test_1",
                            source_chunk_id="chunk_1",
                            page=1,
                        )
                    ],
                )
            ],
            synthesis=ResearchSynthesis(
                document_ids=["doc_test_1"],
                common_topics=[
                    CommonTopic(
                        topic="RAG Optimization",
                        description="Section-aware chunking improves recall.",
                        supporting_document_ids=["doc_test_1"],
                    )
                ],
                research_trends=[],
                contradictory_findings=[],
                uncertainties=[],
            ),
            knowledge_graph=KnowledgeGraph(
                nodes=[
                    GraphNode(
                        node_id="concept_rag",
                        label="RAG",
                        node_type=NodeType.CONCEPT,
                        description="Retrieval Augmented Generation",
                        source_document_ids=["doc_test_1"],
                    )
                ],
                edges=[],
                warnings=[],
            ),
            gap_analysis=GapAnalysis(
                potential_research_gaps=[
                    PotentialResearchGap(
                        gap_id="gap_1",
                        title="Multi-hop Reasoning",
                        description="Evaluation on multi-hop reasoning remains unstudied.",
                        rationale="Corpus focused on single-hop QA.",
                        uncertainty="Limited to current document set.",
                        confidence=0.8,
                        qualification="Scoped strictly to reviewed papers.",
                    )
                ],
                uncertainties=[],
            ),
            processing_status=ProcessingStatus.COMPLETED,
        )


class MockLearning:
    def generate_learning_path(self, documents, input_model):
        return LearningPath(
            title="Adaptive Learning Path",
            steps=[
                LearningStep(
                    step_number=1,
                    concept_id="concept_rag",
                    title="Foundations of RAG",
                    explanation="Understand retrieval-augmented generation architectures.",
                    source_references=[SourceReference(document_id="doc_test_1", chunk_id="chunk_1", page=1)],
                )
            ],
        )

    def generate_quiz(self, documents, input_model):
        return Quiz(
            title="RAG Architecture Quiz",
            questions=[
                QuizQuestion(
                    question="What improves recall in dense retrieval?",
                    options=[
                        QuizOption(key="A", text="Random chunking"),
                        QuizOption(key="B", text="Section-aware chunking"),
                        QuizOption(key="C", text="Removing embeddings"),
                        QuizOption(key="D", text="Disabling indices"),
                    ],
                    correct_answer="B",
                    source_references=[SourceReference(document_id="doc_test_1", chunk_id="chunk_1", page=1)],
                )
            ],
        )


class MockDecision:
    def generate_decision_report(self, documents, input_model):
        return DecisionReport(
            decision_question=input_model.decision_question,
            recommendation=Recommendation(
                direction="Adopt section-aware chunking with hybrid graph indexing.",
                reasoning="Empirical evidence demonstrates 24% higher recall.",
                source_references=[SourceReference(document_id="doc_test_1", chunk_id="chunk_1", page=1)],
            ),
            candidate_comparisons=[],
            tradeoffs=[],
        )


@pytest.fixture
def test_environment(tmp_path: Path):
    """Set up an integrated, isolated test environment with mocked storage and agents."""
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    evidence_dir = tmp_path / "evidence"
    graph_dir = tmp_path / "graphs"
    upload_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    graph_dir.mkdir(parents=True)

    settings = Settings(
        upload_dir=upload_dir,
        processed_dir=processed_dir,
        mongodb_database="test_rki",
        ocr_enabled=False,
    )

    mongo_mock_client = mongomock.MongoClient()
    mongo_db = mongo_mock_client["test_rki"]

    # Wrap in DatabaseManager
    db_mgr = DatabaseManager(settings=settings)
    db_mgr._client = mongo_mock_client
    db_mgr._database = mongo_db

    doc_service = DocumentService(database=db_mgr, settings=settings)
    proc_service = ProcessingService(settings=settings, document_service=doc_service)

    # Setup Member 3 Knowledge RAG Service
    embedder = MockEmbedder(dimension=768)
    vector_store = QdrantVectorStore(client=get_qdrant_client(in_memory=True), vector_size=768)
    evidence_store = EvidenceStore(storage_dir=evidence_dir)
    snapshot_repo = GraphSnapshotRepository(mongo_db)
    graph_store = GraphStore(storage_dir=graph_dir, snapshot_repo=snapshot_repo)
    answer_gen = GroundedAnswerGenerator(mock_mode=True)

    knowledge_svc = KnowledgeRAGService(
        vector_store=vector_store,
        evidence_store=evidence_store,
        graph_store=graph_store,
        mongo_db=mongo_db,
        embedder=embedder,
        answer_generator=answer_gen,
    )

    app = create_app(settings=settings)

    # Overrides for document routes
    app.dependency_overrides[get_database_manager] = lambda: db_mgr
    app.dependency_overrides[get_app_settings] = lambda: settings

    # Wire mocked providers into app state
    app.state.member2_document_provider = IntegratedDocumentProvider(document_service=doc_service)
    app.state.knowledge_service = knowledge_svc

    # Member 2 Agent Runtime with mock workflow & Gemini
    app.state.member2_agent_runtime = AgentRuntime(
        workflow=MockWorkflow(),
        learning_agent=MockLearning(),
        decision_agent=MockDecision(),
    )

    client = TestClient(app)
    return {
        "client": client,
        "app": app,
        "doc_service": doc_service,
        "proc_service": proc_service,
        "knowledge_svc": knowledge_svc,
        "tmp_path": tmp_path,
    }


def test_01_health_endpoints(test_environment):
    client: TestClient = test_environment["client"]

    # Test /api/health
    res1 = client.get("/api/health")
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["status"] == "ok"
    assert "Rapid Knowledge Internalization" in data1["service"]

    # Test /health root alias
    res2 = client.get("/health")
    assert res2.status_code == 200
    assert res2.json()["status"] == "ok"


def test_02_document_upload_single_and_multi(test_environment):
    client: TestClient = test_environment["client"]

    # 1. Single PDF upload (frontend convenience via 'file')
    pdf_content1 = _make_sample_pdf("Deep Learning Advances", "Abstract: Transformers dominate modern NLP models.")
    res_single = client.post(
        "/api/documents/upload",
        files={"file": ("paper_a.pdf", io.BytesIO(pdf_content1), "application/pdf")},
    )
    assert res_single.status_code == 200
    data_single = res_single.json()
    assert data_single["total_uploaded"] == 1
    assert data_single["document_id"] is not None
    doc_id_1 = data_single["document_id"]

    # 2. Multi-PDF upload (Member 1 pipeline via 'files')
    pdf_content2 = _make_sample_pdf("Graph Neural Networks", "GNNs operate on non-Euclidean graph topologies.")
    pdf_content3 = _make_sample_pdf("Reinforcement Learning", "Policy gradient methods optimize expected rewards.")

    res_multi = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("paper_b.pdf", io.BytesIO(pdf_content2), "application/pdf")),
            ("files", ("paper_c.pdf", io.BytesIO(pdf_content3), "application/pdf")),
        ],
    )
    assert res_multi.status_code == 200
    data_multi = res_multi.json()
    assert data_multi["total_uploaded"] == 2
    assert len(data_multi["documents"]) == 2

    # 3. Duplicate detection
    res_dup = client.post(
        "/api/documents/upload",
        files={"file": ("paper_a_dup.pdf", io.BytesIO(pdf_content1), "application/pdf")},
    )
    assert res_dup.status_code == 200
    data_dup = res_dup.json()
    assert data_dup["total_duplicates"] == 1
    assert data_dup["documents"][0]["duplicate"] is True


def test_03_document_processing_and_chunk_retrieval(test_environment):
    client: TestClient = test_environment["client"]

    # Upload a document
    pdf_bytes = _make_sample_pdf(
        "Introduction to Knowledge Internalization",
        "Section 1: Methodology\nWe combine chunking with knowledge graphs.\n"
        "Section 2: Results\nEmpirical benchmarks showed dramatic cognitive load reduction.",
    )
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("knowledge_study.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document_id"]

    # Process document
    proc_res = client.post("/api/documents/process", json={"document_ids": [doc_id]})
    assert proc_res.status_code == 202

    # Verify status
    status_res = client.get(f"/api/documents/status/{doc_id}")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["document_id"] == doc_id
    assert status_data["status"] == "completed"

    # Verify document details and chunks
    detail_res = client.get(f"/api/documents/{doc_id}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert detail_data["document_id"] == doc_id
    assert detail_data["status"] == "completed"

    chunks_res = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    chunks_data = chunks_res.json()
    assert len(chunks_data) >= 1

    first_chunk = chunks_data[0]
    assert first_chunk["document_id"] == doc_id
    assert first_chunk["chunk_id"].startswith(f"{doc_id}_chunk_")
    assert first_chunk["page_start"] == 1


def test_04_knowledge_storage_and_grounded_rag(test_environment):
    client: TestClient = test_environment["client"]

    doc_set_id = "test_set_rag"
    store_payload = {
        "document_set_id": doc_set_id,
        "documents": [
            {
                "document_id": "doc_rag_1",
                "document_set_id": doc_set_id,
                "file_name": "ai_research.pdf",
                "title": "Adaptive AI Systems",
                "chunks": [
                    {
                        "document_id": "doc_rag_1",
                        "document_set_id": doc_set_id,
                        "chunk_id": "chunk_rag_1",
                        "text": "Adaptive learning paths increase retention rates by 35% compared to static curricula.",
                        "page_number": 3,
                        "file_name": "ai_research.pdf",
                        "section": "Findings",
                    }
                ],
            }
        ],
        "extractions": [
            {
                "document_id": "doc_rag_1",
                "concepts": [
                    {
                        "concept_id": "concept_adaptive_learning",
                        "name": "Adaptive Learning",
                        "definition": "Curricula that dynamically adjust difficulty.",
                        "evidence_references": ["chunk_rag_1"],
                    }
                ],
                "findings": [
                    {
                        "finding_id": "f_retention",
                        "statement": "Retention improved 35% with adaptive learning paths.",
                        "evidence_references": ["chunk_rag_1"],
                    }
                ],
            }
        ],
    }

    # Store in OKF + Qdrant + NetworkX + Mongo
    store_res = client.post("/api/knowledge/store", json=store_payload)
    assert store_res.status_code == 200
    store_data = store_res.json()
    assert store_data["document_set_id"] == doc_set_id
    assert store_data["chunks_indexed"] >= 1
    assert store_data["graph_nodes"] >= 1

    # Query using 'question' key
    query_res1 = client.post(
        "/api/knowledge/query",
        json={"question": "What is the retention benefit of adaptive learning?", "document_set_id": doc_set_id},
    )
    assert query_res1.status_code == 200
    assert "answer" in query_res1.json()

    # Query using 'query' key (frontend compatibility)
    query_res2 = client.post(
        "/api/knowledge/query",
        json={"query": "How much does retention increase?", "document_set_id": doc_set_id},
    )
    assert query_res2.status_code == 200
    data2 = query_res2.json()
    assert "answer" in data2
    assert "sources" in data2

    # Graph retrieval by path parameter
    graph_res1 = client.get(f"/api/knowledge/graph/{doc_set_id}")
    assert graph_res1.status_code == 200
    assert "nodes" in graph_res1.json()

    # Graph retrieval by query parameter (frontend compatibility)
    graph_res2 = client.get(f"/api/knowledge/graph?document_set_id={doc_set_id}")
    assert graph_res2.status_code == 200
    assert "nodes" in graph_res2.json()


def test_05_agent_intelligence_endpoints(test_environment):
    client: TestClient = test_environment["client"]
    doc_service = test_environment["doc_service"]

    # Seed a document into doc_service and process it so provider finds chunks
    pdf_bytes = _make_sample_pdf("Agent Study", "Multi-agent systems improve problem solving efficiency.")
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("agents.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document_id"]
    client.post("/api/documents/process", json={"document_ids": [doc_id]})

    # 1. Agent Process
    process_res = client.post(
        "/api/agents/process",
        json={"document_set_id": "default-set", "document_ids": [doc_id]},
    )
    assert process_res.status_code == 200
    proc_json = process_res.json()
    assert "extracted_knowledge" in proc_json
    assert "synthesis" in proc_json

    # 2. Research Insights (path & query)
    res_insights_path = client.get("/api/research/insights/default-set")
    assert res_insights_path.status_code == 200
    assert res_insights_path.json()["document_set_id"] == "default-set"

    res_insights_query = client.get("/api/research/insights?document_set_id=default-set")
    assert res_insights_query.status_code == 200
    assert "common_topics" in res_insights_query.json()

    # 3. Learning Path (POST & GET)
    res_lpath_post = client.post(
        "/api/learning/path",
        json={"document_set_id": "default-set", "learning_goal": "Master multi-agent systems"},
    )
    assert res_lpath_post.status_code == 200
    assert "steps" in res_lpath_post.json()

    res_lpath_get = client.get("/api/learning/path?document_set_id=default-set")
    assert res_lpath_get.status_code == 200
    assert "modules" in res_lpath_get.json()

    # 4. Learning Quiz (POST & GET)
    res_quiz_post = client.post(
        "/api/learning/quiz",
        json={"document_set_id": "default-set", "topic": "Agents", "question_count": 3},
    )
    assert res_quiz_post.status_code == 200
    assert "questions" in res_quiz_post.json()

    res_quiz_get = client.get("/api/learning/quiz?document_set_id=default-set")
    assert res_quiz_get.status_code == 200
    assert "questions" in res_quiz_get.json()

    # 5. Decision Analysis
    decision_res = client.post(
        "/api/decision/analyze",
        json={
            "document_set_id": "default-set",
            "research_question": "Should we adopt hierarchical or decentralized multi-agent architectures?",
            "candidate_approaches": ["Hierarchical", "Decentralized"],
        },
    )
    assert decision_res.status_code == 200
    decision_data = decision_res.json()
    assert "recommendation" in decision_data
    assert decision_data["decision_question"] == "Should we adopt hierarchical or decentralized multi-agent architectures?"


def test_06_evaluation_metrics():
    """Verify evaluation metric calculations for understanding, decision quality, and cognitive load."""
    # 1. Understanding Evaluator
    understanding_eval = UnderstandingEvaluator()
    questions = [
        {"question_id": "q1", "correct_answer": "B", "concept": "Self-Attention"},
        {"question_id": "q2", "correct_answer": "A", "concept": "Positional Encoding"},
    ]
    answers = {"q1": "B", "q2": "A"}
    u_score = understanding_eval.evaluate_quiz(questions, answers)
    assert u_score.quiz_score_pct == 100.0
    assert "Self-Attention" in u_score.concepts_mastered
    assert u_score.retention_index == 1.0

    # 2. Decision Quality Evaluator
    decision_eval = DecisionQualityEvaluator()
    report_dict = {
        "candidate_approaches": [{"name": "Hierarchical", "risks": ["overhead"]}, {"name": "Decentralized"}],
        "tradeoffs": ["Hierarchical adds latency but increases coordination."],
        "citations": ["doc1_chunk1", "doc1_chunk2"],
    }
    d_report = decision_eval.evaluate(report_dict)
    assert d_report.grounding_score > 0.0
    assert d_report.has_tradeoffs is True
    assert d_report.validity_rating in {"HIGH", "MODERATE"}

    # 3. Cognitive Load Evaluator
    cognitive_eval = CognitiveLoadEvaluator()
    raw_paper = "Dense text with thousands of academic characters. " * 50
    structured_summary = "Condensed bullet points of knowledge."
    c_metrics = cognitive_eval.evaluate(raw_paper, structured_summary)
    assert c_metrics.compression_ratio < 1.0
    assert c_metrics.estimated_reading_minutes_saved > 0.0
