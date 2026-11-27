"""LangGraph node implementations coordinating Member 2 agents."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from pydantic import ValidationError

from member2_ai.agents.extraction_agent import ExtractionAgent
from member2_ai.agents.gap_analysis_agent import GapAnalysisAgent
from member2_ai.agents.knowledge_graph_agent import KnowledgeGraphAgent
from member2_ai.agents.schemas import DocumentChunk, ExtractedKnowledge
from member2_ai.agents.synthesis_agent import SynthesisAgent
from member2_ai.orchestrator.state import (
    ProcessingStatus,
    ResearchWorkflowState,
    WorkflowError,
    WorkflowInput,
    WorkflowResult,
)

logger = logging.getLogger(__name__)


def _validate_and_dedupe_chunks(raw_chunks: Any) -> tuple[list[DocumentChunk], list[str]]:
    validated = WorkflowInput(chunks=list(raw_chunks or []))
    doc_ids = list(dict.fromkeys(chunk.document_id for chunk in validated.chunks))
    return validated.chunks, doc_ids


class WorkflowNodes:
    """Factory container binding Member 2 agents to LangGraph state transitions."""

    def __init__(
        self,
        *,
        extraction_agent: ExtractionAgent,
        synthesis_agent: SynthesisAgent,
        knowledge_graph_agent: KnowledgeGraphAgent,
        gap_analysis_agent: GapAnalysisAgent,
    ) -> None:
        self._extraction_agent = extraction_agent
        self._synthesis_agent = synthesis_agent
        self._knowledge_graph_agent = knowledge_graph_agent
        self._gap_analysis_agent = gap_analysis_agent

    def extraction_node(self, state: ResearchWorkflowState) -> dict[str, Any]:
        """Validate input chunks and extract document-level knowledge without duplicate calls."""
        existing_extracted = state.get("extracted_knowledge")
        if existing_extracted:
            doc_ids = list(dict.fromkeys(doc.document_id for doc in existing_extracted))
            return {
                "document_ids": doc_ids,
                "node_statuses": {"extraction": "completed"},
            }

        try:
            chunks, doc_ids = _validate_and_dedupe_chunks(state.get("chunks"))
        except (ValidationError, ValueError, TypeError) as exc:
            return {
                "document_ids": [],
                "extracted_knowledge": [],
                "node_statuses": {"extraction": "failed"},
                "processing_errors": [
                    WorkflowError(
                        stage="extraction",
                        error_type=type(exc).__name__,
                        message=f"Input validation failed: {exc}",
                        recoverable=False,
                    )
                ],
            }

        try:
            extracted = self._extraction_agent.extract(chunks)
        except Exception as exc:
            logger.exception("Extraction node failed: %s", exc)
            return {
                "document_ids": doc_ids,
                "extracted_knowledge": [],
                "node_statuses": {"extraction": "failed"},
                "processing_errors": [
                    WorkflowError(
                        stage="extraction",
                        error_type=type(exc).__name__,
                        message=str(exc),
                        document_ids=doc_ids,
                        chunk_ids=[c.chunk_id for c in chunks],
                        recoverable=False,
                    )
                ],
            }

        errors: list[WorkflowError] = []
        for doc in extracted:
            for chunk_err in doc.processing_errors:
                errors.append(
                    WorkflowError(
                        stage="extraction",
                        error_type=chunk_err.error_type,
                        message=chunk_err.message,
                        document_ids=[chunk_err.document_id],
                        chunk_ids=[chunk_err.chunk_id],
                        recoverable=True,
                    )
                )

        if not extracted:
            errors.append(
                WorkflowError(
                    stage="extraction",
                    error_type="EmptyExtractionError",
                    message="Extraction produced no document knowledge.",
                    document_ids=doc_ids,
                    recoverable=False,
                )
            )
            return {
                "document_ids": doc_ids,
                "extracted_knowledge": [],
                "node_statuses": {"extraction": "failed"},
                "processing_errors": errors,
            }

        all_batches_failed = all(
            not doc.findings and not doc.concepts and not doc.methodologies and bool(doc.processing_errors)
            for doc in extracted
        )
        status = "partial_success" if errors and not all_batches_failed else ("failed" if all_batches_failed else "completed")

        coverage = {
            doc.document_id: {
                "extracted": not (
                    not doc.findings
                    and not doc.concepts
                    and not doc.methodologies
                    and bool(doc.processing_errors)
                ),
                "extraction_errors": len(doc.processing_errors),
            }
            for doc in extracted
        }

        return {
            "chunks": chunks,
            "document_ids": doc_ids,
            "extracted_knowledge": extracted,
            "node_statuses": {"extraction": status},
            "processing_errors": errors,
            "document_coverage": coverage,
        }

    def synthesis_node(self, state: ResearchWorkflowState) -> dict[str, Any]:
        """Synthesize extracted documents; preserves state and records errors on failure."""
        if state.get("synthesis") is not None:
            return {"node_statuses": {"synthesis": "completed"}}

        extracted: list[ExtractedKnowledge] = state.get("extracted_knowledge") or []
        doc_ids = state.get("document_ids") or [d.document_id for d in extracted]
        if not extracted or state.get("node_statuses", {}).get("extraction") == "failed":
            return {
                "synthesis": None,
                "node_statuses": {"synthesis": "skipped"},
            }

        try:
            synthesis = self._synthesis_agent.synthesize(extracted)
        except Exception as exc:
            logger.exception("Synthesis node failed: %s", exc)
            return {
                "synthesis": None,
                "node_statuses": {"synthesis": "failed"},
                "processing_errors": [
                    WorkflowError(
                        stage="synthesis",
                        error_type=type(exc).__name__,
                        message=str(exc),
                        document_ids=doc_ids,
                        recoverable=True,
                    )
                ],
            }

        errors: list[WorkflowError] = []
        omitted = set(synthesis.coverage.omitted_document_ids)
        if omitted or synthesis.coverage.failed_batches > 0:
            errors.append(
                WorkflowError(
                    stage="synthesis",
                    error_type="PartialSynthesisError",
                    message=(
                        f"Synthesis failed for {synthesis.coverage.failed_batches} batch(es); "
                        f"omitted documents: {sorted(omitted)}."
                    ),
                    document_ids=sorted(omitted),
                    recoverable=True,
                )
            )

        coverage = {
            doc_id: {
                "synthesized": doc_id in synthesis.coverage.synthesized_document_ids,
            }
            for doc_id in doc_ids
        }
        status = (
            "failed"
            if not synthesis.coverage.synthesized_document_ids and synthesis.coverage.failed_batches > 0
            else ("partial_success" if errors else "completed")
        )

        return {
            "synthesis": synthesis,
            "node_statuses": {"synthesis": status},
            "processing_errors": errors,
            "document_coverage": coverage,
        }

    def knowledge_graph_node(self, state: ResearchWorkflowState) -> dict[str, Any]:
        """Parallel branch building an evidence-backed KnowledgeGraph without crashing on failure."""
        if state.get("knowledge_graph") is not None:
            return {"node_statuses": {"knowledge_graph": "completed"}}

        extracted: list[ExtractedKnowledge] = state.get("extracted_knowledge") or []
        doc_ids = state.get("document_ids") or [d.document_id for d in extracted]
        if not extracted or state.get("node_statuses", {}).get("extraction") == "failed":
            return {
                "knowledge_graph": None,
                "node_statuses": {"knowledge_graph": "skipped"},
            }

        synthesis = state.get("synthesis")
        try:
            graph = self._knowledge_graph_agent.build_graph(extracted, synthesis=synthesis)
        except Exception as exc:
            logger.exception("Knowledge graph node failed: %s", exc)
            return {
                "knowledge_graph": None,
                "node_statuses": {"knowledge_graph": "failed"},
                "processing_errors": [
                    WorkflowError(
                        stage="knowledge_graph",
                        error_type=type(exc).__name__,
                        message=str(exc),
                        document_ids=doc_ids,
                        recoverable=True,
                    )
                ],
            }

        graph_doc_ids = {
            doc_id for node in graph.nodes for doc_id in node.source_document_ids
        }
        coverage = {
            doc_id: {"in_knowledge_graph": doc_id in graph_doc_ids}
            for doc_id in doc_ids
        }
        return {
            "knowledge_graph": graph,
            "node_statuses": {"knowledge_graph": "completed"},
            "document_coverage": coverage,
        }

    def gap_analysis_node(self, state: ResearchWorkflowState) -> dict[str, Any]:
        """Parallel branch computing qualified GapAnalysis without crashing on failure."""
        if state.get("gap_analysis") is not None:
            return {"node_statuses": {"gap_analysis": "completed"}}

        extracted: list[ExtractedKnowledge] = state.get("extracted_knowledge") or []
        doc_ids = state.get("document_ids") or [d.document_id for d in extracted]
        if not extracted or state.get("node_statuses", {}).get("extraction") == "failed":
            return {
                "gap_analysis": None,
                "node_statuses": {"gap_analysis": "skipped"},
            }

        synthesis = state.get("synthesis")
        try:
            gap_analysis = self._gap_analysis_agent.analyze(
                extracted,
                synthesis=synthesis,
                knowledge_graph=None,
            )
        except Exception as exc:
            logger.exception("Gap analysis node failed: %s", exc)
            return {
                "gap_analysis": None,
                "node_statuses": {"gap_analysis": "failed"},
                "processing_errors": [
                    WorkflowError(
                        stage="gap_analysis",
                        error_type=type(exc).__name__,
                        message=str(exc),
                        document_ids=doc_ids,
                        recoverable=True,
                    )
                ],
            }

        gap_docs = set(gap_analysis.document_ids)
        coverage = {
            doc_id: {"in_gap_analysis": doc_id in gap_docs}
            for doc_id in doc_ids
        }
        return {
            "gap_analysis": gap_analysis,
            "node_statuses": {"gap_analysis": "completed"},
            "document_coverage": coverage,
        }

    def consolidation_node(self, state: ResearchWorkflowState) -> dict[str, Any]:
        """Consolidate outputs from extraction, synthesis, and both parallel branches."""
        extracted = state.get("extracted_knowledge") or []
        synthesis = state.get("synthesis")
        knowledge_graph = state.get("knowledge_graph")
        gap_analysis = state.get("gap_analysis")
        doc_ids = state.get("document_ids") or [d.document_id for d in extracted]
        node_statuses = dict(state.get("node_statuses") or {})
        errors = list(state.get("processing_errors") or [])

        # Merge per-document coverage across stages
        merged_coverage: dict[str, dict[str, Any]] = {}
        synthesized_set = (
            set(synthesis.coverage.synthesized_document_ids) if synthesis is not None else set()
        )
        graph_docs = (
            {d for node in knowledge_graph.nodes for d in node.source_document_ids}
            if knowledge_graph is not None
            else set()
        )
        gap_docs = set(gap_analysis.document_ids) if gap_analysis is not None else set()

        for doc in extracted:
            doc_id = doc.document_id
            merged_coverage[doc_id] = {
                "extracted": True,
                "extraction_errors": len(doc.processing_errors),
                "synthesized": doc_id in synthesized_set,
                "in_knowledge_graph": doc_id in graph_docs,
                "in_gap_analysis": doc_id in gap_docs,
            }
        for doc_id in doc_ids:
            merged_coverage.setdefault(
                doc_id,
                {
                    "extracted": False,
                    "extraction_errors": 0,
                    "synthesized": False,
                    "in_knowledge_graph": False,
                    "in_gap_analysis": False,
                },
            )

        extraction_status = node_statuses.get("extraction", "failed")
        branch_statuses = [
            node_statuses.get("synthesis", "skipped"),
            node_statuses.get("knowledge_graph", "skipped"),
            node_statuses.get("gap_analysis", "skipped"),
        ]

        if not extracted or extraction_status == "failed":
            overall_status = ProcessingStatus.FAILED
        elif (
            all(s == "completed" for s in [extraction_status, *branch_statuses])
            and not errors
        ):
            overall_status = ProcessingStatus.COMPLETED
        else:
            overall_status = ProcessingStatus.PARTIAL_SUCCESS

        node_statuses["consolidation"] = "completed"
        result = WorkflowResult(
            extracted_knowledge=extracted,
            synthesis=synthesis,
            knowledge_graph=knowledge_graph,
            gap_analysis=gap_analysis,
            document_ids=doc_ids,
            processing_status=overall_status,
            processing_errors=errors,
            node_statuses=node_statuses,
            document_coverage=merged_coverage,
        )

        return {
            "processing_status": overall_status,
            "node_statuses": node_statuses,
            "document_coverage": merged_coverage,
            "final_result": result,
        }


def is_transient_workflow_error(exc: Exception) -> bool:
    """Return True for transient network/rate-limit/timeout exceptions."""
    from member2_ai.agents.gemini_service import GeminiRateLimitError, GeminiTimeoutError

    return isinstance(
        exc,
        (TimeoutError, ConnectionError, GeminiRateLimitError, GeminiTimeoutError),
    )
