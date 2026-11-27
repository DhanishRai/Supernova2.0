"""Pydantic data models for Member 2 document chunks and extracted knowledge."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


def _validate_non_blank(value: str, field_name: str) -> str:
    """Strip surrounding whitespace and reject blank strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace.")
    return cleaned


class SourceReference(BaseModel):
    """Traceable reference pointing back to a specific source document chunk."""

    document_id: str = Field(..., min_length=1, description="Identifier of the source document.")
    chunk_id: str = Field(..., min_length=1, description="Identifier of the source chunk.")
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Page number where the referenced content appears.",
    )
    quote: Optional[str] = Field(
        default=None,
        description="Short supporting excerpt from the source chunk.",
    )

    @field_validator("document_id", "chunk_id")
    @classmethod
    def _check_ids(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("quote")
    @classmethod
    def _normalize_quote(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class DocumentChunk(BaseModel):
    """A single paginated text chunk extracted from an ingested document."""

    document_id: str = Field(..., min_length=1, description="Identifier of the parent document.")
    chunk_id: str = Field(..., min_length=1, description="Unique identifier of this chunk.")
    text: str = Field(..., min_length=1, description="Raw textual content of the chunk.")
    page: int = Field(..., ge=0, description="Page number of the chunk within the document.")

    @field_validator("document_id", "chunk_id", "text")
    @classmethod
    def _check_required_text(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class Concept(BaseModel):
    """A domain concept, definition, or key term extracted from a document."""

    name: str = Field(..., min_length=1, description="Canonical name of the concept.")
    definition: str = Field(..., min_length=1, description="Contextual definition or explanation.")
    importance: Optional[str] = Field(
        default=None,
        description="Significance of this concept within the document.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references supporting this concept.",
    )

    @field_validator("name", "definition")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class Finding(BaseModel):
    """An empirical or analytical finding reported in a document."""

    claim: str = Field(..., min_length=1, description="Core finding or result statement.")
    evidence: Optional[str] = Field(
        default=None,
        description="Supporting quantitative or qualitative evidence.",
    )
    confidence: Optional[str] = Field(
        default=None,
        description="Strength or certainty of the finding as stated in the source.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references supporting this finding.",
    )

    @field_validator("claim")
    @classmethod
    def _check_claim(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class Methodology(BaseModel):
    """A research method, architecture, or experimental procedure."""

    name: str = Field(..., min_length=1, description="Name of the methodology or technique.")
    description: str = Field(..., min_length=1, description="How the methodology operates.")
    tools_or_datasets: list[str] = Field(
        default_factory=list,
        description="Datasets, tools, or benchmarks used by the methodology.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references describing this methodology.",
    )

    @field_validator("name", "description")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class Limitation(BaseModel):
    """A stated constraint, threat to validity, or unresolved gap."""

    description: str = Field(..., min_length=1, description="Description of the limitation or gap.")
    impact: Optional[str] = Field(
        default=None,
        description="Impact of the limitation on results or generalization.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references noting this limitation.",
    )

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class ExtractedKnowledge(BaseModel):
    """Structured knowledge representation extracted from a document."""

    document_id: str = Field(..., min_length=1, description="Identifier of the source document.")
    research_problem: str = Field(
        ...,
        min_length=1,
        description="Primary research problem or central question addressed.",
    )
    objectives: list[str] = Field(
        default_factory=list,
        description="Key objectives or goals of the document.",
    )
    concepts: list[Concept] = Field(
        default_factory=list,
        description="Key domain concepts extracted from the document.",
    )
    findings: list[Finding] = Field(
        default_factory=list,
        description="Key findings and empirical outcomes.",
    )
    methodologies: list[Methodology] = Field(
        default_factory=list,
        description="Methodologies and experimental setups described.",
    )
    limitations: list[Limitation] = Field(
        default_factory=list,
        description="Stated limitations, constraints, or future gaps.",
    )

    @field_validator("document_id", "research_problem")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("objectives")
    @classmethod
    def _clean_objectives(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item and item.strip()]
