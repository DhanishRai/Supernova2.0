"""HTTP request and response schemas for Member 2 agent endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from member2_ai.agents.decision_agent import DecisionReport
from member2_ai.agents.learning_agent import LearningPath, Quiz, QuizDifficulty, UserLevel
from member2_ai.agents.schemas import (
    CommonTopic,
    ContradictoryFinding,
    EvidenceItem,
    ExtractedKnowledge,
    GapAnalysis,
    KnowledgeGraph,
    PotentialResearchGap,
    ResearchSynthesis,
    ResearchTrend,
)
from member2_ai.orchestrator.state import ProcessingStatus, WorkflowError


class ProcessRequest(BaseModel):
    document_set_id: str = Field(..., min_length=1)
    document_ids: list[str] = Field(..., min_length=1)

    @field_validator("document_set_id")
    @classmethod
    def _clean_set_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("document_set_id must not be blank.")
        return value

    @field_validator("document_ids")
    @classmethod
    def _clean_doc_ids(cls, values: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(value.strip() for value in values if value and value.strip()))
        if not cleaned:
            raise ValueError("document_ids must contain at least one non-blank ID.")
        return cleaned


class ProcessResponse(BaseModel):
    extracted_knowledge: list[ExtractedKnowledge] = Field(default_factory=list)
    synthesis: ResearchSynthesis | None = None
    knowledge_graph: KnowledgeGraph | None = None
    gap_analysis: GapAnalysis | None = None
    workflow_status: ProcessingStatus
    errors: list[WorkflowError] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    node_statuses: dict[str, str] = Field(default_factory=dict)


class LearningPathRequest(BaseModel):
    document_set_id: str = Field(..., min_length=1)
    learning_goal: str = Field(..., min_length=1)
    user_level: UserLevel = UserLevel.INTERMEDIATE

    @field_validator("document_set_id", "learning_goal")
    @classmethod
    def _nonblank_text(cls, value: str, info) -> str:
        value = value.strip()
        if not value:
            raise ValueError(f"{info.field_name} must not be blank.")
        return value


class QuizRequest(BaseModel):
    document_set_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    difficulty: QuizDifficulty = QuizDifficulty.INTERMEDIATE
    question_count: int = Field(default=5, ge=1, le=50)

    @field_validator("document_set_id", "topic")
    @classmethod
    def _nonblank_text(cls, value: str, info) -> str:
        value = value.strip()
        if not value:
            raise ValueError(f"{info.field_name} must not be blank.")
        return value


class DecisionRequest(BaseModel):
    document_set_id: str = Field(..., min_length=1)
    research_question: str = Field(..., min_length=1)
    candidate_approaches: list[str] = Field(default_factory=list)
    context: str = Field(default="")

    @field_validator("document_set_id", "research_question")
    @classmethod
    def _nonblank_text(cls, value: str, info) -> str:
        value = value.strip()
        if not value:
            raise ValueError(f"{info.field_name} must not be blank.")
        return value


class KnowledgeGraphSummary(BaseModel):
    node_count: int = 0
    edge_count: int = 0
    node_labels: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResearchInsightsResponse(BaseModel):
    document_set_id: str
    common_topics: list[CommonTopic] = Field(default_factory=list)
    research_trends: list[ResearchTrend] = Field(default_factory=list)
    contradictory_findings: list[ContradictoryFinding] = Field(default_factory=list)
    research_gaps: list[PotentialResearchGap] = Field(default_factory=list)
    knowledge_graph_summary: KnowledgeGraphSummary
    evidence_assessments: list[EvidenceItem] = Field(default_factory=list)
    workflow_status: ProcessingStatus
    errors: list[WorkflowError] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    keyInsights: list[Any] = Field(default_factory=list)
    contradictions: list[Any] = Field(default_factory=list)
    trends: list[Any] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: dict[str, str]


__all__ = [
    "DecisionRequest", "ErrorResponse", "KnowledgeGraphSummary", "LearningPathRequest",
    "ProcessRequest", "ProcessResponse", "QuizRequest", "ResearchInsightsResponse",
]
