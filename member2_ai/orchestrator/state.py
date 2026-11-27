"""Typed shared state and result contracts for the LangGraph multi-agent workflow."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator

from member2_ai.agents.schemas import (
    DocumentChunk,
    ExtractedKnowledge,
    GapAnalysis,
    KnowledgeGraph,
    ResearchSynthesis,
)


class ProcessingStatus(str, Enum):
    """Overall execution status of the multi-agent workflow."""

    PENDING = "pending"
    COMPLETED = "completed"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class WorkflowError(BaseModel):
    """Structured non-crashing error emitted by a workflow stage."""

    stage: str = Field(..., min_length=1, description="Workflow stage or node name.")
    error_type: str = Field(..., min_length=1, description="Exception or error category.")
    message: str = Field(..., min_length=1, description="Human-readable error details.")
    document_ids: list[str] = Field(
        default_factory=list,
        description="Document identifiers impacted by this error.",
    )
    chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk identifiers impacted by this error, if applicable.",
    )
    recoverable: bool = Field(
        default=True,
        description="Whether downstream stages could still continue with partial results.",
    )

    @field_validator("stage", "error_type", "message")
    @classmethod
    def _non_blank(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must not be empty.")
        return cleaned


class WorkflowInput(BaseModel):
    """Validated input payload for running the research internalization workflow."""

    chunks: list[DocumentChunk] = Field(..., min_length=1)
    workflow_timeout_seconds: Optional[float] = Field(default=120.0, gt=0.0)

    @field_validator("chunks")
    @classmethod
    def _deduplicate_chunks(cls, values: list[DocumentChunk]) -> list[DocumentChunk]:
        seen: set[tuple[str, str]] = set()
        deduped: list[DocumentChunk] = []
        for chunk in values:
            key = (chunk.document_id, chunk.chunk_id)
            if key not in seen:
                seen.add(key)
                deduped.append(chunk)
        return deduped


class WorkflowResult(BaseModel):
    """Consolidated workflow output ready for downstream consumption or Member 3 storage."""

    extracted_knowledge: list[ExtractedKnowledge] = Field(default_factory=list)
    synthesis: Optional[ResearchSynthesis] = None
    knowledge_graph: Optional[KnowledgeGraph] = None
    gap_analysis: Optional[GapAnalysis] = None
    document_ids: list[str] = Field(default_factory=list)
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    processing_errors: list[WorkflowError] = Field(default_factory=list)
    node_statuses: dict[str, str] = Field(default_factory=dict)
    document_coverage: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize the workflow output to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


def _merge_errors(
    existing: Optional[list[WorkflowError]],
    incoming: Optional[list[WorkflowError]],
) -> list[WorkflowError]:
    merged: list[WorkflowError] = list(existing or [])
    seen = {(e.stage, e.error_type, e.message, tuple(e.document_ids), tuple(e.chunk_ids)) for e in merged}
    for item in incoming or []:
        key = (
            item.stage,
            item.error_type,
            item.message,
            tuple(item.document_ids),
            tuple(item.chunk_ids),
        )
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


def _merge_dicts(
    existing: Optional[dict[str, Any]],
    incoming: Optional[dict[str, Any]],
) -> dict[str, Any]:
    merged = dict(existing or {})
    if incoming:
        merged.update(incoming)
    return merged


class ResearchWorkflowState(TypedDict, total=False):
    """Typed shared LangGraph state across extraction, synthesis, graph, gap, and consolidation."""

    chunks: list[DocumentChunk]
    document_ids: list[str]
    extracted_knowledge: list[ExtractedKnowledge]
    synthesis: Optional[ResearchSynthesis]
    knowledge_graph: Optional[KnowledgeGraph]
    gap_analysis: Optional[GapAnalysis]
    processing_status: ProcessingStatus
    processing_errors: Annotated[list[WorkflowError], _merge_errors]
    node_statuses: Annotated[dict[str, str], _merge_dicts]
    document_coverage: Annotated[dict[str, dict[str, Any]], _merge_dicts]
    final_result: WorkflowResult
