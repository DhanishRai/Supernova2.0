"""LangGraph multi-agent workflow orchestrating Member 2 intelligence agents."""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from pydantic import ValidationError

from member2_ai.agents.extraction_agent import ExtractionAgent
from member2_ai.agents.gap_analysis_agent import GapAnalysisAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.knowledge_graph_agent import KnowledgeGraphAgent
from member2_ai.agents.schemas import DocumentChunk
from member2_ai.agents.synthesis_agent import SynthesisAgent
from member2_ai.orchestrator.nodes import WorkflowNodes, is_transient_workflow_error
from member2_ai.orchestrator.process_runner import run_isolated_worker
from member2_ai.orchestrator.state import (
    ProcessingStatus,
    ResearchWorkflowState,
    WorkflowError,
    WorkflowInput,
    WorkflowResult,
)

logger = logging.getLogger(__name__)


class _SerializedGeminiService:
    """Serialize requests made by parallel LangGraph branches in one worker."""

    def __init__(self, service: GeminiService) -> None:
        self._service = service
        self._lock = threading.Lock()

    def generate_json(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._service.generate_json(*args, **kwargs)


def _workflow_process_target(payload: dict[str, Any]) -> dict[str, Any]:
    """Spawn entry point: construct Gemini and LangGraph only inside the child."""
    service = _SerializedGeminiService(GeminiService())
    workflow = ResearchWorkflow(
        gemini_service=service,
        node_retry_attempts=payload["node_retry_attempts"],
        node_timeout_seconds=payload["node_timeout_seconds"],
        workflow_timeout_seconds=None,
        process_isolated=False,
    )
    result = workflow._run_local(payload["chunks"])
    return result.model_dump(mode="json")


class ResearchWorkflow:
    """Coordinates extraction, synthesis, graph/gap branches, and consolidation.

    Production instances use a spawn-based child process by default. Dependency-
    injected instances run inline, which keeps deterministic unit tests and host
    supplied test doubles compatible without introducing unkillable threads.
    """

    def __init__(
        self,
        *,
        gemini_service: Optional[GeminiService] = None,
        extraction_agent: Optional[ExtractionAgent] = None,
        synthesis_agent: Optional[SynthesisAgent] = None,
        knowledge_graph_agent: Optional[KnowledgeGraphAgent] = None,
        gap_analysis_agent: Optional[GapAnalysisAgent] = None,
        node_retry_attempts: int = 2,
        node_timeout_seconds: Optional[float] = None,
        workflow_timeout_seconds: Optional[float] = 120.0,
        process_isolated: Optional[bool] = None,
    ) -> None:
        if node_retry_attempts < 1:
            raise ValueError("node_retry_attempts must be >= 1.")
        if node_timeout_seconds is not None and node_timeout_seconds <= 0:
            raise ValueError("node_timeout_seconds must be > 0.")
        if workflow_timeout_seconds is not None and workflow_timeout_seconds <= 0:
            raise ValueError("workflow_timeout_seconds must be > 0.")

        has_injected_dependencies = gemini_service is not None or any(
            agent is not None
            for agent in (extraction_agent, synthesis_agent, knowledge_graph_agent, gap_analysis_agent)
        )
        self.process_isolated = (
            not has_injected_dependencies if process_isolated is None else process_isolated
        )
        self.node_retry_attempts = node_retry_attempts
        self.node_timeout_seconds = node_timeout_seconds
        self.workflow_timeout_seconds = workflow_timeout_seconds

        if self.process_isolated:
            # Critical: never construct a Gemini SDK client in the parent process.
            self.extraction_agent = None
            self.synthesis_agent = None
            self.knowledge_graph_agent = None
            self.gap_analysis_agent = None
            self._nodes = None
            self.graph = None
            return

        needs_default_service = any(
            agent is None
            for agent in (extraction_agent, synthesis_agent, knowledge_graph_agent, gap_analysis_agent)
        )
        shared_service = gemini_service if gemini_service is not None else (GeminiService() if needs_default_service else None)
        self.extraction_agent = extraction_agent or ExtractionAgent(shared_service)  # type: ignore[arg-type]
        self.synthesis_agent = synthesis_agent or SynthesisAgent(shared_service)  # type: ignore[arg-type]
        self.knowledge_graph_agent = knowledge_graph_agent or KnowledgeGraphAgent(shared_service)  # type: ignore[arg-type]
        self.gap_analysis_agent = gap_analysis_agent or GapAnalysisAgent(shared_service)  # type: ignore[arg-type]
        self._nodes = WorkflowNodes(
            extraction_agent=self.extraction_agent,
            synthesis_agent=self.synthesis_agent,
            knowledge_graph_agent=self.knowledge_graph_agent,
            gap_analysis_agent=self.gap_analysis_agent,
        )
        self.graph = self._compile_graph()

    def _compile_graph(self):
        retry_policy = RetryPolicy(
            initial_interval=0.2,
            backoff_factor=2.0,
            max_interval=4.0,
            max_attempts=self.node_retry_attempts,
            jitter=False,
            retry_on=is_transient_workflow_error,
        )
        builder = StateGraph(ResearchWorkflowState)
        builder.add_node("extraction", self._nodes.extraction_node, retry_policy=retry_policy, timeout=self.node_timeout_seconds)
        builder.add_node("synthesis", self._nodes.synthesis_node, retry_policy=retry_policy, timeout=self.node_timeout_seconds)
        builder.add_node("knowledge_graph", self._nodes.knowledge_graph_node, retry_policy=retry_policy, timeout=self.node_timeout_seconds)
        builder.add_node("gap_analysis", self._nodes.gap_analysis_node, retry_policy=retry_policy, timeout=self.node_timeout_seconds)
        builder.add_node("consolidation", self._nodes.consolidation_node)
        builder.add_edge(START, "extraction")
        builder.add_edge("extraction", "synthesis")
        builder.add_edge("synthesis", "knowledge_graph")
        builder.add_edge("synthesis", "gap_analysis")
        builder.add_edge(["knowledge_graph", "gap_analysis"], "consolidation")
        builder.add_edge("consolidation", END)
        return builder.compile(name="member2_research_workflow")

    def run(
        self,
        chunks: Sequence[DocumentChunk | dict[str, Any]],
        *,
        timeout_seconds: Optional[float] = None,
    ) -> WorkflowResult:
        """Run the workflow; process-isolated instances enforce a hard deadline."""
        effective_timeout = timeout_seconds if timeout_seconds is not None else self.workflow_timeout_seconds
        if effective_timeout is not None and effective_timeout <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        try:
            validated = WorkflowInput(
                chunks=[c if isinstance(c, DocumentChunk) else DocumentChunk.model_validate(c) for c in chunks],
                workflow_timeout_seconds=effective_timeout,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            return self._failure([], "input_validation", type(exc).__name__, f"Invalid workflow input: {exc}")

        serialized_chunks = [chunk.model_dump(mode="json") for chunk in validated.chunks]
        if not self.process_isolated:
            return self._run_local(serialized_chunks)
        if effective_timeout is None:
            return self._failure(
                list(dict.fromkeys(chunk.document_id for chunk in validated.chunks)),
                "workflow", "InvalidWorkflowTimeout", "Process-isolated workflow requires a bounded timeout.",
            )

        outcome = run_isolated_worker(
            _workflow_process_target,
            {
                "chunks": serialized_chunks,
                "node_retry_attempts": self.node_retry_attempts,
                "node_timeout_seconds": self.node_timeout_seconds,
            },
            timeout_seconds=effective_timeout,
        )
        doc_ids = list(dict.fromkeys(chunk.document_id for chunk in validated.chunks))
        if outcome.status == "completed":
            try:
                result = WorkflowResult.model_validate(outcome.value)
            except (ValidationError, TypeError, ValueError) as exc:
                return self._failure(doc_ids, "workflow_worker", "WorkerSerializationError", f"Worker returned an invalid workflow result: {exc}")
            if result.processing_status == ProcessingStatus.COMPLETED and any(
                result.node_statuses.get(stage) != "completed"
                for stage in ("extraction", "synthesis", "knowledge_graph", "gap_analysis", "consolidation")
            ):
                return self._failure(doc_ids, "workflow_worker", "InvalidWorkflowStateError", "Worker reported completion with an incomplete required stage.")
            return result

        status = "WorkflowDeadlineExceeded" if outcome.status == "timed_out" else (outcome.error_type or "WorkflowWorkerError")
        stage = "workflow" if outcome.status == "timed_out" else "workflow_worker"
        return self._failure(doc_ids, stage, status, outcome.error_message or "Workflow worker failed.", recoverable=outcome.status == "timed_out")

    def _run_local(self, chunks: Sequence[DocumentChunk | dict[str, Any]]) -> WorkflowResult:
        """Run in the current process for explicit dependency-injected tests."""
        try:
            validated_chunks = [c if isinstance(c, DocumentChunk) else DocumentChunk.model_validate(c) for c in chunks]
        except (ValidationError, ValueError, TypeError) as exc:
            return self._failure([], "input_validation", type(exc).__name__, f"Invalid workflow input: {exc}")
        doc_ids = list(dict.fromkeys(chunk.document_id for chunk in validated_chunks))
        initial_state: ResearchWorkflowState = {
            "chunks": validated_chunks,
            "document_ids": doc_ids,
            "processing_status": ProcessingStatus.PENDING,
            "processing_errors": [],
            "node_statuses": {},
            "document_coverage": {},
        }
        try:
            final_state = self.graph.invoke(initial_state)
        except Exception as exc:
            logger.exception("Research workflow graph failed")
            return self._failure(doc_ids, "workflow", type(exc).__name__, "Workflow execution failed; see server logs for details.")
        result = final_state.get("final_result")
        if isinstance(result, WorkflowResult):
            return result
        return WorkflowResult(
            extracted_knowledge=final_state.get("extracted_knowledge") or [],
            synthesis=final_state.get("synthesis"),
            knowledge_graph=final_state.get("knowledge_graph"),
            gap_analysis=final_state.get("gap_analysis"),
            document_ids=final_state.get("document_ids") or doc_ids,
            processing_status=final_state.get("processing_status", ProcessingStatus.FAILED),
            processing_errors=final_state.get("processing_errors") or [],
            node_statuses=final_state.get("node_statuses") or {},
            document_coverage=final_state.get("document_coverage") or {},
        )

    @staticmethod
    def _failure(
        document_ids: list[str], stage: str, error_type: str, message: str, *, recoverable: bool = False
    ) -> WorkflowResult:
        return WorkflowResult(
            document_ids=document_ids,
            processing_status=ProcessingStatus.FAILED,
            processing_errors=[WorkflowError(
                stage=stage, error_type=error_type, message=message,
                document_ids=document_ids, recoverable=recoverable,
            )],
            node_statuses={stage: "timed_out" if error_type == "WorkflowDeadlineExceeded" else "failed"},
        )
