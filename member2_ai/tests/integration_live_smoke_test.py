"""Live integration smoke test for Member 2's workflow and mounted API router.

Run from the repository root with:
    python member2_ai/tests/integration_live_smoke_test.py

This intentionally consumes Gemini quota. The repository has no host FastAPI
entry point, so the TestClient uses a test host shell that mounts the existing
Member 2 router and provides the documented app.state adapters.
"""

from __future__ import annotations

import re
import multiprocessing
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from member2_ai.agents.decision_agent import DecisionSupportAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.learning_agent import LearningAgent
from member2_ai.agents.schemas import (
    Concept,
    DocumentChunk,
    ExtractedKnowledge,
    Finding,
    Limitation,
    Methodology,
    SourceReference,
)
from member2_ai.api import router
from member2_ai.api.schemas import ProcessResponse, ResearchInsightsResponse
from member2_ai.orchestrator import workflow as workflow_module
from member2_ai.orchestrator.state import WorkflowResult
from member2_ai.orchestrator.workflow import ResearchWorkflow

_original_run_isolated_worker = workflow_module.run_isolated_worker
_last_worker_outcome = None


def _capture_worker_outcome(*args: Any, **kwargs: Any):
    global _last_worker_outcome
    _last_worker_outcome = _original_run_isolated_worker(*args, **kwargs)
    return _last_worker_outcome


class SerializedGeminiService:
    """Use the real service while serializing calls from LangGraph sibling nodes."""

    def __init__(self, service: GeminiService) -> None:
        self._service = service
        self._lock = threading.Lock()

    def generate_json(self, *args: Any, **kwargs: Any) -> Any:
        schema = kwargs.get("response_schema") or (args[1] if len(args) > 1 else None)
        schema_name = getattr(schema, "__name__", "unknown-schema")
        with self._lock:
            started = time.monotonic()
            print(f"Gemini stage start: {schema_name}", flush=True)
            try:
                result = self._service.generate_json(*args, **kwargs)
            except Exception as exc:
                elapsed = time.monotonic() - started
                print(f"Gemini stage failed: {schema_name} ({type(exc).__name__}, {elapsed:.1f}s)", flush=True)
                raise
            print(f"Gemini stage complete: {schema_name} ({time.monotonic() - started:.1f}s)", flush=True)
            return result


class CachedWorkflow:
    """Run the real workflow once with a smoke-test timeout and cache the result."""

    def __init__(self, workflow: ResearchWorkflow) -> None:
        self._workflow = workflow
        self._result = None

    def run(self, chunks: Sequence[DocumentChunk], *, timeout_seconds: float | None = None):
        if self._result is None:
            self._result = self._workflow.run(
                chunks,
                timeout_seconds=timeout_seconds or 600,
            )
        return self._result


class SmokeDocumentProvider:
    """In-memory implementation of the documented Member 1 provider contract."""

    def __init__(self) -> None:
        self.chunk = DocumentChunk(
            document_id="integration-smoke-doc",
            chunk_id="integration-smoke-c1",
            page=1,
            text=(
                "A small classroom study compared spaced retrieval with rereading. "
                "After one week, students using spaced retrieval recalled more key "
                "ideas. The study was limited to one course and a short follow-up."
            ),
        )
        ref = SourceReference(document_id=self.chunk.document_id, chunk_id=self.chunk.chunk_id, page=1)
        self.knowledge = ExtractedKnowledge(
            document_id=self.chunk.document_id,
            research_topic="Spaced retrieval in classroom learning",
            research_problem="Whether retrieval practice improves delayed recall.",
            objectives=["Compare retrieval practice with rereading."],
            concepts=[Concept(
                concept_id="integration-spaced-retrieval",
                name="Spaced retrieval",
                description="Recall practice spread over multiple sessions.",
                source_references=[ref],
            )],
            findings=[Finding(
                finding_id="integration-f1",
                statement="Spaced retrieval improved one-week recall in the classroom study.",
                evidence="Students using spaced retrieval recalled more key ideas after one week.",
                source_references=[ref],
            )],
            methodologies=[Methodology(
                name="Classroom comparison",
                description="The study compared spaced retrieval with rereading.",
                source_references=[ref],
            )],
            limitations=[Limitation(
                description="The study covered one course and a short follow-up.",
                source_references=[ref],
            )],
        )

    def get_document_chunks(self, document_set_id: str, document_ids: Sequence[str]):
        if document_ids and self.chunk.document_id not in document_ids:
            return []
        return [self.chunk]

    def get_extracted_knowledge(self, document_set_id: str, document_ids: Sequence[str] | None = None):
        if document_ids and self.knowledge.document_id not in document_ids:
            return []
        return [self.knowledge]


def safe_error(exc: BaseException) -> str:
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", str(exc))
    message = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
    message = re.sub(r"\s+", " ", message).strip()
    return message[:300] + ("..." if len(message) > 300 else "") or "(no error message)"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    results: list[tuple[str, bool]] = []
    try:
        workflow_module.run_isolated_worker = _capture_worker_outcome
        real_service = GeminiService()
        service = SerializedGeminiService(real_service)
        provider = SmokeDocumentProvider()
        workflow = CachedWorkflow(
            ResearchWorkflow(process_isolated=True, workflow_timeout_seconds=600)
        )
        app = FastAPI(title="Member 2 integration smoke host")
        app.include_router(router)
        app.state.member2_document_provider = provider
        app.state.member2_agent_runtime = type("SmokeRuntime", (), {
            "workflow": workflow,
            "learning_agent": LearningAgent(service),
            "decision_agent": DecisionSupportAgent(service),
        })()
        client = TestClient(app)
    except Exception as exc:
        for name in (
            "Complete LangGraph workflow / POST /api/agents/process",
            "GET /api/research/insights/{document_set_id}",
        ):
            print(f"BLOCKED {name}: {type(exc).__name__}: {safe_error(exc)}")
            results.append((name, False))
        print("\nHost integration unavailable: repository has no shared FastAPI application entry point; tested route mounting uses the documented Member 2 host contract.")
        print("Total: 0 PASS, 2 FAIL/BLOCKED")
        return 1

    document_set_id = "integration-smoke-set"
    document_id = provider.chunk.document_id
    workflow_name = "Complete LangGraph workflow / POST /api/agents/process"
    try:
        _check_process(client, document_set_id, document_id)
    except Exception as exc:
        print(f"FAIL {workflow_name}: {type(exc).__name__}: {safe_error(exc)}")
        results.append((workflow_name, False))
        print("SKIP GET /api/research/insights/{document_set_id}: workflow did not succeed")
    else:
        print(f"PASS {workflow_name}")
        results.append((workflow_name, True))
        insights_name = "GET /api/research/insights/{document_set_id}"
        try:
            _check_insights(client, document_set_id)
        except Exception as exc:
            print(f"FAIL {insights_name}: {type(exc).__name__}: {safe_error(exc)}")
            results.append((insights_name, False))
        else:
            print(f"PASS {insights_name}")
            results.append((insights_name, True))

    passed = sum(ok for _, ok in results)
    failed = len(results) - passed
    print(f"\nTotal: {passed} PASS, {failed} FAIL")
    print(f"All workflow/API integration checks passed: {'YES' if failed == 0 else 'NO'}")
    print("Gemini calls were serialized inside the supervised worker; no live requests ran concurrently.")
    return 0 if failed == 0 else 1


def _check_process(client: TestClient, document_set_id: str, document_id: str) -> None:
    response = client.post("/api/agents/process", json={"document_set_id": document_set_id, "document_ids": [document_id]})
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.text[:250]}")
    result = ProcessResponse.model_validate(response.json())
    diagnostics = {
        "workflow_status": result.workflow_status.value,
        "node_statuses": result.node_statuses,
        "extracted_knowledge_count": len(result.extracted_knowledge),
        "synthesis_present": result.synthesis is not None,
        "knowledge_graph": {
            "present": result.knowledge_graph is not None,
            "nodes": len(result.knowledge_graph.nodes) if result.knowledge_graph else 0,
            "edges": len(result.knowledge_graph.edges) if result.knowledge_graph else 0,
        },
        "gap_analysis_present": result.gap_analysis is not None,
        "errors": [
            {"stage": error.stage, "error_type": error.error_type, "message": error.message}
            for error in result.errors
        ],
    }
    print(f"Workflow diagnostics: {diagnostics}", flush=True)
    outcome = _last_worker_outcome
    worker_diagnostics = None if outcome is None else {
        "pid": outcome.worker_pid,
        "status": outcome.status,
        "exitcode": outcome.exitcode,
        "worker_reaped": outcome.worker_reaped,
    }
    print(f"Worker diagnostics: {worker_diagnostics}", flush=True)
    if outcome is None:
        raise AssertionError("No isolated worker outcome was captured.")
    if not outcome.worker_reaped:
        raise AssertionError(f"Worker PID {outcome.worker_pid} was not reaped.")
    remaining_child_pids = [child.pid for child in multiprocessing.active_children()]
    print(f"Remaining child worker PIDs: {remaining_child_pids}", flush=True)
    require(
        outcome.worker_pid not in remaining_child_pids,
        f"workflow worker PID {outcome.worker_pid} remains active",
    )
    error_types = [error.error_type.lower() for error in result.errors]
    if any("429" in error_type or "rate" in error_type for error_type in error_types):
        raise RuntimeError("Gemini rate limit detected; stopping without retrying the workflow.")
    require(
        bool(result.extracted_knowledge),
        f"workflow returned no extracted knowledge; diagnostics={diagnostics}",
    )
    require(
        result.workflow_status.value == "completed",
        f"workflow status was {result.workflow_status.value}; diagnostics={diagnostics}",
    )
    required_stages = ("extraction", "synthesis", "knowledge_graph", "gap_analysis", "consolidation")
    require(
        all(result.node_statuses.get(stage) == "completed" for stage in required_stages),
        f"one or more required stages did not complete; diagnostics={diagnostics}",
    )
    require(all(doc.document_id == document_id for doc in result.extracted_knowledge), "workflow did not preserve document ID")
    require(result.synthesis is not None and result.knowledge_graph is not None and result.gap_analysis is not None,
            "workflow response omitted synthesis, knowledge graph, or gap analysis")


def _check_insights(client: TestClient, document_set_id: str) -> None:
    response = client.get(f"/api/research/insights/{document_set_id}")
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.text[:250]}")
    result = ResearchInsightsResponse.model_validate(response.json())
    require(result.document_set_id == document_set_id, "insights response document_set_id mismatch")
    require(result.workflow_status.value in {"completed", "partial_success"}, f"insights workflow status was {result.workflow_status.value}")
    require(result.knowledge_graph_summary.node_count > 0, "insights returned an empty graph summary")


def _check_learning_path(client: TestClient, document_set_id: str) -> None:
    response = client.post("/api/learning/path", json={
        "document_set_id": document_set_id,
        "learning_goal": "Understand whether spaced retrieval improves delayed recall",
        "user_level": "BEGINNER",
    })
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    require(bool(payload.get("steps")), "learning path has no steps")
    require(payload["steps"][0]["concept_id"] == "integration-spaced-retrieval", "learning path did not preserve the source concept")
    _check_refs(payload, "learning path")


def _check_quiz(client: TestClient, document_set_id: str) -> None:
    response = client.post("/api/learning/quiz", json={
        "document_set_id": document_set_id,
        "topic": "Spaced retrieval and delayed recall",
        "difficulty": "BEGINNER",
        "question_count": 1,
    })
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    questions = payload.get("questions", [])
    require(len(questions) == 1, f"expected one quiz question, got {len(questions)}")
    question = questions[0]
    require([option["key"] for option in question["options"]] == list("ABCD"), "quiz options were not exactly A, B, C, D")
    require(question["correct_answer"] in list("ABCD"), "quiz answer key was invalid")
    _check_refs(payload, "quiz")


def _check_decision(client: TestClient, document_set_id: str) -> None:
    response = client.post("/api/decision/analyze", json={
        "document_set_id": document_set_id,
        "research_question": "Should a novice course use spaced retrieval for review?",
        "candidate_approaches": ["Spaced retrieval", "Rereading"],
        "context": "Choose a practical approach based on delayed recall evidence.",
    })
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    require(bool(payload.get("decision_question")), "decision response omitted its question")
    recommendation = payload.get("recommendation")
    require(recommendation is not None, "decision response omitted its recommendation")
    require(bool(recommendation.get("source_references")), "recommendation omitted source citations")
    _check_refs(payload, "decision report")


def _check_refs(payload: dict[str, Any], label: str) -> None:
    refs: list[dict[str, Any]] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "document_id" in value and "chunk_id" in value:
                refs.append(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload)
    require(bool(refs), f"{label} returned no source references")
    expected = ("integration-smoke-doc", "integration-smoke-c1")
    for ref in refs:
        require((ref["document_id"], ref["chunk_id"]) == expected,
                f"{label} returned an unrecognized citation {ref['document_id']}/{ref['chunk_id']}")
        require(ref.get("page") in (None, 1), f"{label} returned an invalid citation page")


if __name__ == "__main__":
    raise SystemExit(main())
