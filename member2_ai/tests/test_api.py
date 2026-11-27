"""HTTP contract tests with in-memory provider and agent doubles."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from member2_ai.agents.decision_agent import DecisionReport, Recommendation
from member2_ai.agents.gemini_service import GeminiAPIError
from member2_ai.agents.learning_agent import (
    LearningPath,
    LearningStep,
    Quiz,
    QuizDifficulty,
    QuizOption,
    QuizQuestion,
)
from member2_ai.agents.schemas import (
    DocumentChunk,
    ExtractedKnowledge,
    Finding,
    SourceReference,
)
from member2_ai.api import router
from member2_ai.api.dependencies import DocumentSetNotFoundError
from member2_ai.orchestrator.state import ProcessingStatus, WorkflowError, WorkflowResult


def _doc() -> ExtractedKnowledge:
    return ExtractedKnowledge(
        document_id="doc-1", research_problem="How to improve recall?",
        findings=[Finding(finding_id="f1", statement="Recall improved.", evidence="Recall rose 20%.", source_document_id="doc-1", source_chunk_id="c1", page=1)],
    )


class _Provider:
    missing = False
    empty = False
    malformed = False

    def get_document_chunks(self, document_set_id: str, document_ids: Sequence[str]):
        if self.missing:
            raise DocumentSetNotFoundError(document_set_id)
        if self.empty:
            return []
        if self.malformed:
            return [{"document_id": "doc-1", "text": "bad chunk"}]
        return [DocumentChunk(document_id="doc-1", chunk_id="c1", page=1, text="Recall rose 20%.")]

    def get_extracted_knowledge(self, document_set_id: str, document_ids=None):
        if self.missing:
            raise DocumentSetNotFoundError(document_set_id)
        if self.empty:
            return []
        return [_doc()]


class _Workflow:
    failure = False

    def run(self, chunks):
        if self.failure:
            raise RuntimeError("secret internal detail")
        return WorkflowResult(
            extracted_knowledge=[_doc()],
            processing_status=ProcessingStatus.COMPLETED,
        )


class _Learning:
    failure = False

    def generate_learning_path(self, documents, input_model):
        if self.failure:
            raise GeminiAPIError("secret api key should not leak")
        return LearningPath(steps=[LearningStep(
            step_number=1, concept_id="concept-1", title="Recall", explanation="Review recall.",
            source_references=[SourceReference(document_id="doc-1", chunk_id="c1", page=1)],
        )])

    def generate_quiz(self, documents, input_model):
        return Quiz(questions=[QuizQuestion(
            question="What changed?", options=[QuizOption(key=k, text=k) for k in "ABCD"],
            correct_answer="A", source_references=[SourceReference(document_id="doc-1", chunk_id="c1", page=1)],
        )])


class _Decision:
    def generate_decision_report(self, documents, input_model):
        return DecisionReport(
            decision_question=input_model.decision_question,
            recommendation=Recommendation(
                direction="Pilot recall practice.", reasoning="Supported by the finding.",
                source_references=[SourceReference(document_id="doc-1", chunk_id="c1", page=1)],
            ),
        )


def _client(provider=None, workflow=None, learning=None, decision=None) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.member2_document_provider = provider or _Provider()
    app.state.member2_agent_runtime = type("Runtime", (), {
        "workflow": workflow or _Workflow(),
        "learning_agent": learning or _Learning(),
        "decision_agent": decision or _Decision(),
    })()
    return TestClient(app)


class TestAgentRoutes:
    def test_router_registers_paths_on_host_app_without_creating_an_app(self) -> None:
        paths = {route.path for route in router.routes}
        assert {
            "/api/agents/process", "/api/research/insights/{document_set_id}",
            "/api/learning/path", "/api/learning/quiz", "/api/decision/analyze",
        } <= paths

    def test_process_endpoint_returns_workflow_result_and_json(self) -> None:
        response = _client().post("/api/agents/process", json={"document_set_id": "set-1", "document_ids": ["doc-1"]})
        assert response.status_code == 200
        assert response.json()["workflow_status"] == "completed"
        assert response.json()["extracted_knowledge"][0]["document_id"] == "doc-1"

    def test_insights_endpoint_returns_available_sections(self) -> None:
        response = _client().get("/api/research/insights/set-1")
        assert response.status_code == 200
        assert response.json()["document_set_id"] == "set-1"
        assert "knowledge_graph_summary" in response.json()

    def test_learning_path_and_quiz_preserve_citations(self) -> None:
        client = _client()
        path = client.post("/api/learning/path", json={"document_set_id": "set-1", "learning_goal": "Recall better"})
        quiz = client.post("/api/learning/quiz", json={"document_set_id": "set-1", "topic": "Recall", "question_count": 1})
        assert path.status_code == quiz.status_code == 200
        assert path.json()["steps"][0]["source_references"][0]["chunk_id"] == "c1"
        assert quiz.json()["questions"][0]["source_references"][0]["document_id"] == "doc-1"

    def test_decision_endpoint_returns_recommendation_citation(self) -> None:
        response = _client().post("/api/decision/analyze", json={"document_set_id": "set-1", "research_question": "What should we test?"})
        assert response.status_code == 200
        assert response.json()["recommendation"]["source_references"][0]["chunk_id"] == "c1"

    def test_schema_validation_returns_422(self) -> None:
        response = _client().post("/api/learning/quiz", json={"document_set_id": "set-1", "topic": "Recall", "question_count": 0})
        assert response.status_code == 422
        blank = _client().post("/api/decision/analyze", json={"document_set_id": "set-1", "research_question": "   "})
        assert blank.status_code == 422

    def test_retrieval_schema_errors_return_sanitized_422(self) -> None:
        provider = _Provider()
        provider.malformed = True
        response = _client(provider=provider).post("/api/agents/process", json={"document_set_id": "set-1", "document_ids": ["doc-1"]})
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_document_data"

    def test_partial_workflow_error_details_are_sanitized(self) -> None:
        class WorkflowWithError:
            def run(self, chunks):
                return WorkflowResult(
                    processing_status=ProcessingStatus.PARTIAL_SUCCESS,
                    processing_errors=[WorkflowError(stage="synthesis", error_type="Secret", message="private token value")],
                )

        response = _client(workflow=WorkflowWithError()).post(
            "/api/agents/process", json={"document_set_id": "set-1", "document_ids": ["doc-1"]}
        )
        assert response.status_code == 200
        assert "private token" not in response.text
        assert response.json()["errors"][0]["message"] == "This workflow stage failed; see server logs for details."

    def test_missing_document_set_and_documents_return_404(self) -> None:
        provider = _Provider()
        provider.missing = True
        assert _client(provider=provider).get("/api/research/insights/set-missing").status_code == 404
        provider = _Provider()
        provider.empty = True
        assert _client(provider=provider).post("/api/learning/path", json={"document_set_id": "set-1", "learning_goal": "Study"}).status_code == 404

    def test_agent_failures_are_sanitized(self) -> None:
        learning = _Learning()
        learning.failure = True
        response = _client(learning=learning).post("/api/learning/path", json={"document_set_id": "set-1", "learning_goal": "Study"})
        assert response.status_code == 500
        assert "secret" not in response.text

    def test_workflow_failure_is_sanitized(self) -> None:
        workflow = _Workflow()
        workflow.failure = True
        response = _client(workflow=workflow).post("/api/agents/process", json={"document_set_id": "set-1", "document_ids": ["doc-1"]})
        assert response.status_code == 500
        assert "secret" not in response.text
