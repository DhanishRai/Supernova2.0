"""Open Knowledge Format (OKF) Pydantic schemas for Rapid Knowledge Internalization."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class EvidenceReference(BaseModel):
    """Exact source evidence reference preserving original document location and passage."""

    evidence_id: str = Field(..., min_length=1, description="Stable deterministic identifier.")
    document_id: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    original_passage: str = Field(..., min_length=1, description="Verbatim source passage.")
    file_name: Optional[str] = None
    section: Optional[str] = None
    char_start: Optional[int] = Field(default=None, ge=0)
    char_end: Optional[int] = Field(default=None, ge=0)

    @field_validator("evidence_id", "document_id", "chunk_id", "original_passage")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class DocumentChunk(BaseModel):
    """Source document chunk contract supplied by Member 1."""

    document_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    file_name: str = Field(..., min_length=1)
    section: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("document_id", "document_set_id", "chunk_id", "text", "file_name")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class Document(BaseModel):
    """Research paper / document representation within a document set."""

    document_id: str = Field(..., min_length=1)
    document_set_id: str = Field(..., min_length=1)
    file_name: str = Field(..., min_length=1)
    title: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = Field(default=None, ge=1900, le=2100)
    total_pages: Optional[int] = Field(default=None, ge=1)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class _BaseKnowledgeEntity(BaseModel):
    """Base schema for structured knowledge entities extracted from research papers."""

    id: str = Field(..., min_length=1, description="Stable deterministic identifier.")
    document_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "document_id", "name")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Entity field must not be empty.")
        return cleaned


class Concept(_BaseKnowledgeEntity):
    """Core domain concept or technical term."""

    entity_type: Literal["concept"] = "concept"


class ResearchProblem(_BaseKnowledgeEntity):
    """Problem or challenge addressed by the research."""

    entity_type: Literal["research_problem"] = "research_problem"


class Objective(_BaseKnowledgeEntity):
    """Research goal or objective."""

    entity_type: Literal["objective"] = "objective"


class Methodology(_BaseKnowledgeEntity):
    """Method, architecture, algorithm, or experimental setup."""

    entity_type: Literal["methodology"] = "methodology"


class Finding(_BaseKnowledgeEntity):
    """Empirical result, conclusion, or key discovery."""

    entity_type: Literal["finding"] = "finding"


class Limitation(_BaseKnowledgeEntity):
    """Acknowledged constraint, weakness, or threat to validity."""

    entity_type: Literal["limitation"] = "limitation"


class ResearchGap(_BaseKnowledgeEntity):
    """Open question or future work gap identified in the paper."""

    entity_type: Literal["research_gap"] = "research_gap"


class KnowledgeRelationship(BaseModel):
    """Directed relationship connecting two knowledge entities."""

    id: str = Field(..., min_length=1, description="Stable deterministic identifier.")
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    relationship_type: str = Field(..., min_length=1)
    description: Optional[str] = None
    weight: float = Field(default=1.0, ge=0.0)
    document_id: Optional[str] = None
    evidence_references: list[EvidenceReference] = Field(default_factory=list)

    @field_validator("id", "source_id", "target_id", "relationship_type")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Relationship field must not be empty.")
        return cleaned


class Member2ExtractionOutput(BaseModel):
    """Structured agent extraction output contract supplied by Member 2 for one paper."""

    document_id: str = Field(..., min_length=1)
    concepts: list[dict[str, Any] | str] = Field(default_factory=list)
    research_problems: list[dict[str, Any] | str] = Field(default_factory=list)
    objectives: list[dict[str, Any] | str] = Field(default_factory=list)
    methodologies: list[dict[str, Any] | str] = Field(default_factory=list)
    findings: list[dict[str, Any] | str] = Field(default_factory=list)
    limitations: list[dict[str, Any] | str] = Field(default_factory=list)
    research_gaps: list[dict[str, Any] | str] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    evidence_references: list[dict[str, Any]] = Field(default_factory=list)


class UnifiedKnowledgeBundle(BaseModel):
    """Unified multi-paper Open Knowledge Format bundle for a single document_set_id."""

    schema_version: str = Field(default="1.0.0")
    document_set_id: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    documents: list[Document] = Field(default_factory=list)
    concepts: list[Concept] = Field(default_factory=list)
    research_problems: list[ResearchProblem] = Field(default_factory=list)
    objectives: list[Objective] = Field(default_factory=list)
    methodologies: list[Methodology] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    limitations: list[Limitation] = Field(default_factory=list)
    research_gaps: list[ResearchGap] = Field(default_factory=list)
    relationships: list[KnowledgeRelationship] = Field(default_factory=list)

    def all_entities(self) -> list[_BaseKnowledgeEntity]:
        """Return all knowledge entities across all categories."""
        return [
            *self.concepts,
            *self.research_problems,
            *self.objectives,
            *self.methodologies,
            *self.findings,
            *self.limitations,
            *self.research_gaps,
        ]

    def all_entity_ids(self) -> set[str]:
        """Return the set of all entity IDs in this bundle."""
        return {entity.id for entity in self.all_entities()}

    def all_chunks_by_id(self) -> dict[str, DocumentChunk]:
        """Return a lookup map of chunk_id -> DocumentChunk across all documents."""
        return {
            chunk.chunk_id: chunk
            for doc in self.documents
            for chunk in doc.chunks
        }


class ValidationResult(BaseModel):
    """Result of validating a UnifiedKnowledgeBundle."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
