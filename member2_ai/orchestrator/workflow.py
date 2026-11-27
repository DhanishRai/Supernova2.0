"""LangGraph multi-agent workflow orchestrating Member 2 intelligence agents."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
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
from member2_ai.orchestrator.state import (
    ProcessingStatus,
    ResearchWorkflowState,
    WorkflowError,
    WorkflowInput,
    WorkflowResult,
)


class ResearchWorkflow:
    """Coordinates Extraction, Synthesis, parallel Graph & Gap Analysis, and Consolidation."""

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
    ) -> None:
        if node_retry_attempts < 1:
            raise ValueError("node_retry_attempts must be >= 1.")
        if node_timeout_seconds is not None and node_timeout_seconds <= 0:
            raise ValueError("node_timeout_seconds must be > 0.")
        if workflow_timeout_seconds is not None and workflow_timeout_seconds <= 0:
            raise ValueError("workflow_timeout_seconds must be > 0.")

        needs_default_service = any(
            agent is None
            for agent in (
                extraction_agent,
                synthesis_agent,
                knowledge_graph_agent,
                gap_analysis_agent,
            )
        )
        shared_service = (
            gemini_service
            if gemini_service is not None
            else (GeminiService() if needs_default_service else None)
        )

        self.extraction_agent = extraction_agent or ExtractionAgent(shared_service)  # type: ignore[arg-type]
        self.synthesis_agent = synthesis_agent or SynthesisAgent(shared_service)  # type: ignore[arg-type]
        self.knowledge_graph_agent = knowledge_graph_agent or KnowledgeGraphAgent(shared_service)  # type: ignore[arg-type]
        self.gap_analysis_agent = gap_analysis_agent or GapAnalysisAgent(shared_service)  # type: ignore[arg-type]

        self.node_retry_attempts = node_retry_attempts
        self.node_timeout_seconds = node_timeout_seconds
        self.workflow_timeout_seconds = workflow_timeout_seconds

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
        builder.add_node(
            "extraction",
            self._nodes.extraction_node,
            retry_policy=retry_policy,
            timeout=self.node_timeout_seconds,
        )
        builder.add_node(
            "synthesis",
            self._nodes.synthesis_node,
            retry_policy=retry_policy,
            timeout=self.node_timeout_seconds,
        )
        builder.add_node(
            "knowledge_graph",
            self._nodes.knowledge_graph_node,
            retry_policy=retry_policy,
            timeout=self.node_timeout_seconds,
        )
        builder.add_node(
            "gap_analysis",
            self._nodes.gap_analysis_node,
            retry_policy=retry_policy,
            timeout=self.node_timeout_seconds,
        )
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
        """Execute the full LangGraph workflow over chunks from one or more papers."""
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.workflow_timeout_seconds
        )
        if effective_timeout is not None and effective_timeout <= 0:
            raise ValueError("timeout_seconds must be > 0.")

        try:
            validated = WorkflowInput(
                chunks=[
                    c if isinstance(c, DocumentChunk) else DocumentChunk.model_validate(c)
                    for c in chunks
                ],
                workflow_timeout_seconds=effective_timeout,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            return WorkflowResult(
                document_ids=[],
                processing_status=ProcessingStatus.FAILED,
                processing_errors=[
                    WorkflowError(
                        stage="input_validation",
                        error_type=type(exc).__name__,
                        message=f"Invalid workflow input: {exc}",
                        recoverable=False,
                    )
                ],
                node_statuses={"input_validation": "failed"},
            )

        doc_ids = list(dict.fromkeys(chunk.document_id for chunk in validated.chunks))
        initial_state: ResearchWorkflowState = {
            "chunks": validated.chunks,
            "document_ids": doc_ids,
            "processing_status": ProcessingStatus.PENDING,
            "processing_errors": [],
            "node_statuses": {},
            "document_coverage": {},
        }

        if effective_timeout is None:
            final_state = self.graph.invoke(initial_state)
        else:
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(self.graph.invoke, initial_state)
            try:
                final_state = future.result(timeout=effective_timeout)
            except FuturesTimeoutError:
                future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                return WorkflowResult(
                    document_ids=doc_ids,
                    processing_status=ProcessingStatus.FAILED,
                    processing_errors=[
                        WorkflowError(
                            stage="workflow",
                            error_type="TimeoutError",
                            message=(
                                f"Workflow execution exceeded timeout of {effective_timeout:.2f}s."
                            ),
                            document_ids=doc_ids,
                            recoverable=False,
                        )
                    ],
                    node_statuses={"workflow": "timed_out"},
                )
            else:
                executor.shutdown(wait=True)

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
