"""Pydantic data models for Member 2 document chunks and extracted knowledge."""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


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

    concept_id: str = Field(
        default_factory=lambda: f"concept-{uuid4().hex[:8]}",
        min_length=1,
        description="Unique identifier of the extracted concept.",
    )
    name: str = Field(..., min_length=1, description="Canonical name of the concept.")
    description: str = Field(
        ...,
        min_length=1,
        description="Contextual description or definition of the concept.",
    )
    definition: Optional[str] = Field(
        default=None,
        description="Alias for contextual definition of the concept.",
    )
    importance: Optional[str] = Field(
        default=None,
        description="Significance of this concept within the document.",
    )
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of source chunks mentioning or defining this concept.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references supporting this concept.",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_description_and_definition_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        description = payload.get("description")
        definition = payload.get("definition")
        if (description is None or not str(description).strip()) and definition is not None:
            payload["description"] = definition
        elif (definition is None or not str(definition).strip()) and description is not None:
            payload["definition"] = description
        return payload

    @field_validator("concept_id", "name", "description")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("source_chunk_ids")
    @classmethod
    def _clean_chunk_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))

    @model_validator(mode="after")
    def _sync_chunk_ids_and_definition(self) -> Concept:
        if not self.definition:
            self.definition = self.description
        if self.source_references:
            ref_chunk_ids = [ref.chunk_id for ref in self.source_references]
            self.source_chunk_ids = list(dict.fromkeys([*self.source_chunk_ids, *ref_chunk_ids]))
        return self


class Finding(BaseModel):
    """An empirical or analytical finding reported in a document."""

    finding_id: str = Field(
        default_factory=lambda: f"finding-{uuid4().hex[:8]}",
        min_length=1,
        description="Unique identifier of the extracted finding.",
    )
    statement: str = Field(..., min_length=1, description="Core finding or result statement.")
    claim: Optional[str] = Field(
        default=None,
        description="Alias for the core finding statement.",
    )
    evidence: str = Field(
        default="",
        description="Original supporting passage, metric, or observation from the source.",
    )
    confidence: Optional[str] = Field(
        default=None,
        description="Strength or certainty of the finding as stated in the source.",
    )
    source_document_id: str = Field(
        default="",
        description="Document identifier where this finding appears.",
    )
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Page number where this finding appears.",
    )
    source_chunk_id: str = Field(
        default="",
        description="Chunk identifier where this finding appears.",
    )
    source_references: list[SourceReference] = Field(
        default_factory=list,
        description="Source chunk references supporting this finding.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_finding_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        statement = payload.get("statement")
        claim = payload.get("claim")
        if (statement is None or not str(statement).strip()) and claim is not None:
            payload["statement"] = claim
        elif (claim is None or not str(claim).strip()) and statement is not None:
            payload["claim"] = statement

        if payload.get("evidence") is None:
            payload["evidence"] = ""
        if payload.get("source_document_id") is None:
            payload["source_document_id"] = ""
        if payload.get("source_chunk_id") is None:
            payload["source_chunk_id"] = ""
        return payload

    @field_validator("finding_id", "statement")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("evidence", "source_document_id", "source_chunk_id")
    @classmethod
    def _strip_optional_strings(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def _sync_provenance(self) -> Finding:
        if not self.claim:
            self.claim = self.statement
        if self.source_references:
            primary = self.source_references[0]
            if not self.source_document_id:
                self.source_document_id = primary.document_id
            if not self.source_chunk_id:
                self.source_chunk_id = primary.chunk_id
            if self.page is None:
                self.page = primary.page
        elif self.source_document_id and self.source_chunk_id:
            self.source_references = [
                SourceReference(
                    document_id=self.source_document_id,
                    chunk_id=self.source_chunk_id,
                    page=self.page,
                    quote=self.evidence or None,
                )
            ]
        return self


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


class ChunkProcessingError(BaseModel):
    """Structured error record for a chunk whose extraction batch failed."""

    document_id: str = Field(..., min_length=1, description="Identifier of the affected document.")
    chunk_id: str = Field(..., min_length=1, description="Identifier of the affected chunk.")
    page: Optional[int] = Field(default=None, ge=0, description="Page number of the affected chunk.")
    batch_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Zero-based index of the failed batch.",
    )
    error_type: str = Field(..., min_length=1, description="Exception or error category name.")
    message: str = Field(..., min_length=1, description="Human-readable failure description.")


class ExtractedKnowledge(BaseModel):
    """Structured knowledge representation extracted from a document."""

    document_id: str = Field(..., min_length=1, description="Identifier of the source document.")
    research_topic: str = Field(
        default="Unknown",
        min_length=1,
        description="Main research topic covered by the document.",
    )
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
    processing_errors: list[ChunkProcessingError] = Field(
        default_factory=list,
        description="Structured errors for chunks that failed during extraction.",
    )

    @field_validator("document_id", "research_topic", "research_problem")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("objectives")
    @classmethod
    def _clean_objectives(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item and item.strip()]
