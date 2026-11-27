"""Pydantic data models for Member 2 document chunks and extracted knowledge."""

from __future__ import annotations

from enum import Enum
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


class EvidenceReference(BaseModel):
    """Cross-paper evidence citation linked to a document and optional finding/chunk/page."""

    document_id: str = Field(..., min_length=1, description="Source document identifier.")
    finding_id: Optional[str] = Field(
        default=None,
        description="Finding identifier within the source document, if applicable.",
    )
    chunk_id: Optional[str] = Field(
        default=None,
        description="Chunk identifier within the source document, if available.",
    )
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Page number within the source document, if available.",
    )
    quote: Optional[str] = Field(
        default=None,
        description="Original supporting evidence passage, if available.",
    )

    @field_validator("document_id")
    @classmethod
    def _check_doc_id(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("finding_id", "chunk_id", "quote")
    @classmethod
    def _normalize_optional_str(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


def _dedupe_evidence_refs(refs: list[EvidenceReference]) -> list[EvidenceReference]:
    seen: set[tuple[str, Optional[str], Optional[str], Optional[int]]] = set()
    result: list[EvidenceReference] = []
    for ref in refs:
        key = (ref.document_id, ref.finding_id, ref.chunk_id, ref.page)
        if key not in seen:
            seen.add(key)
            result.append(ref)
    return result


class _SynthesisComparisonBase(BaseModel):
    """Shared base model for evidence-backed cross-paper comparison items."""

    description: str = Field(..., min_length=1, description="Synthesis comparison statement.")
    supporting_document_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of documents supporting this comparison.",
    )
    supporting_finding_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of findings supporting this comparison.",
    )
    evidence_references: list[EvidenceReference] = Field(
        default_factory=list,
        description="Preserved source references backing this comparison.",
    )

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("supporting_document_ids", "supporting_finding_ids")
    @classmethod
    def _clean_id_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))


class CommonTopic(_SynthesisComparisonBase):
    """A shared research topic appearing across multiple papers."""

    topic: str = Field(..., min_length=1, description="Canonical name of the shared topic.")

    @field_validator("topic")
    @classmethod
    def _check_topic(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class CommonFinding(_SynthesisComparisonBase):
    """A finding supported by multiple independent documents."""


class ContradictoryFinding(_SynthesisComparisonBase):
    """A conflicting or diverging finding across papers with two-sided evidence."""

    is_genuine_contradiction: bool = Field(
        default=True,
        description="True when findings directly conflict; False when driven by dataset/condition differences.",
    )
    contextual_differences: Optional[str] = Field(
        default=None,
        description="Differences in datasets, populations, conditions, or methodologies explaining the divergence.",
    )
    side_a_summary: str = Field(..., min_length=1, description="Summary of the first position.")
    side_a_document_ids: list[str] = Field(default_factory=list)
    side_a_finding_ids: list[str] = Field(default_factory=list)
    side_a_evidence_references: list[EvidenceReference] = Field(default_factory=list)
    side_b_summary: str = Field(..., min_length=1, description="Summary of the opposing position.")
    side_b_document_ids: list[str] = Field(default_factory=list)
    side_b_finding_ids: list[str] = Field(default_factory=list)
    side_b_evidence_references: list[EvidenceReference] = Field(default_factory=list)

    @field_validator("side_a_summary", "side_b_summary")
    @classmethod
    def _check_side_summaries(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator(
        "side_a_document_ids",
        "side_a_finding_ids",
        "side_b_document_ids",
        "side_b_finding_ids",
    )
    @classmethod
    def _clean_side_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))

    @model_validator(mode="after")
    def _aggregate_both_sides(self) -> ContradictoryFinding:
        self.supporting_document_ids = list(
            dict.fromkeys(
                [
                    *self.supporting_document_ids,
                    *self.side_a_document_ids,
                    *self.side_b_document_ids,
                ]
            )
        )
        self.supporting_finding_ids = list(
            dict.fromkeys(
                [
                    *self.supporting_finding_ids,
                    *self.side_a_finding_ids,
                    *self.side_b_finding_ids,
                ]
            )
        )
        self.evidence_references = _dedupe_evidence_refs(
            [
                *self.evidence_references,
                *self.side_a_evidence_references,
                *self.side_b_evidence_references,
            ]
        )
        return self


class MethodologyComparison(_SynthesisComparisonBase):
    """Comparison of repeated or diverging methodologies across papers."""

    methodology_name: str = Field(
        ...,
        min_length=1,
        description="Name of the methodology or methodological dimension compared.",
    )
    approach_differences: Optional[str] = Field(
        default=None,
        description="Key differences in experimental setup, datasets, or assumptions across papers.",
    )

    @field_validator("methodology_name")
    @classmethod
    def _check_methodology_name(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class RecurringLimitation(_SynthesisComparisonBase):
    """A limitation reported across multiple papers."""


class ResearchTrend(_SynthesisComparisonBase):
    """An overarching research trend synthesized from the supplied papers."""

    trend: str = Field(..., min_length=1, description="Short title of the observed research trend.")

    @field_validator("trend")
    @classmethod
    def _check_trend(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)


class DocumentContribution(BaseModel):
    """Per-document participation and provenance completeness record."""

    document_id: str = Field(..., min_length=1)
    findings_count: int = Field(default=0, ge=0)
    concepts_count: int = Field(default=0, ge=0)
    methodologies_count: int = Field(default=0, ge=0)
    limitations_count: int = Field(default=0, ge=0)
    has_missing_source_references: bool = False
    included_in_synthesis: bool = True
    batch_index: Optional[int] = Field(default=None, ge=0)


class SynthesisCoverage(BaseModel):
    """Tracks document inclusion, omissions, and batch execution during synthesis."""

    total_documents_supplied: int = Field(default=0, ge=0)
    synthesized_document_ids: list[str] = Field(default_factory=list)
    omitted_document_ids: list[str] = Field(default_factory=list)
    document_contributions: list[DocumentContribution] = Field(default_factory=list)
    total_batches: int = Field(default=0, ge=0)
    failed_batches: int = Field(default=0, ge=0)


class ResearchSynthesis(BaseModel):
    """Cross-paper synthesis output comparing multiple ExtractedKnowledge records."""

    document_ids: list[str] = Field(default_factory=list)
    common_topics: list[CommonTopic] = Field(default_factory=list)
    common_findings: list[CommonFinding] = Field(default_factory=list)
    contradictory_findings: list[ContradictoryFinding] = Field(default_factory=list)
    methodology_comparisons: list[MethodologyComparison] = Field(default_factory=list)
    recurring_limitations: list[RecurringLimitation] = Field(default_factory=list)
    research_trends: list[ResearchTrend] = Field(default_factory=list)
    coverage: SynthesisCoverage = Field(default_factory=SynthesisCoverage)
    uncertainties: list[str] = Field(default_factory=list)


class NodeType(str, Enum):
    """Canonical node types in the provisional Member 3 knowledge graph contract."""

    CONCEPT = "CONCEPT"
    RESEARCH_PAPER = "RESEARCH_PAPER"
    FINDING = "FINDING"
    METHODOLOGY = "METHODOLOGY"
    RESEARCH_GAP = "RESEARCH_GAP"


class RelationshipType(str, Enum):
    """Canonical directed relationship types in the provisional knowledge graph contract."""

    IS_A = "IS_A"
    USES = "USES"
    DEPENDS_ON = "DEPENDS_ON"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    RELATED_TO = "RELATED_TO"


class GraphNode(BaseModel):
    """A deduplicated entity node in the evidence-backed knowledge graph."""

    node_id: str = Field(..., min_length=1, description="Deterministic unique node identifier.")
    node_type: NodeType = Field(..., description="Semantic category of the node.")
    label: str = Field(..., min_length=1, description="Short human-readable node label.")
    description: str = Field(
        default="",
        description="Concise contextual description of the node entity.",
    )
    source_document_ids: list[str] = Field(
        default_factory=list,
        description="Source document identifiers contributing to this node.",
    )

    @field_validator("node_id", "label")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("description")
    @classmethod
    def _strip_description(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_document_ids")
    @classmethod
    def _clean_doc_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))


class GraphEdge(BaseModel):
    """A directed, evidence-backed relationship connecting two GraphNode endpoints."""

    edge_id: str = Field(..., min_length=1, description="Deterministic unique edge identifier.")
    source_node_id: str = Field(..., min_length=1, description="Origin GraphNode identifier.")
    target_node_id: str = Field(..., min_length=1, description="Destination GraphNode identifier.")
    relationship_type: RelationshipType = Field(..., description="Semantic relationship type.")
    evidence: str = Field(default="", description="Supporting evidence text for the relationship.")
    source_document_ids: list[str] = Field(
        default_factory=list,
        description="Document identifiers supporting this relationship.",
    )
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk identifiers supporting this relationship.",
    )
    page_references: list[int] = Field(
        default_factory=list,
        description="Zero- or one-based page numbers where evidence appears.",
    )
    confidence: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Normalized confidence score in [0.0, 1.0].",
    )

    @field_validator("edge_id", "source_node_id", "target_node_id")
    @classmethod
    def _check_required_ids(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("evidence")
    @classmethod
    def _strip_evidence(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_document_ids", "source_chunk_ids")
    @classmethod
    def _clean_id_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))

    @field_validator("page_references")
    @classmethod
    def _validate_pages(cls, values: list[int]) -> list[int]:
        cleaned: list[int] = []
        seen: set[int] = set()
        for page in values:
            if page < 0:
                raise ValueError(f"page_references entries must be >= 0, got {page}.")
            if page not in seen:
                seen.add(page)
                cleaned.append(page)
        return cleaned


class KnowledgeGraph(BaseModel):
    """JSON-compatible knowledge graph payload following the provisional Member 3 contract."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph_integrity(self) -> KnowledgeGraph:
        node_ids: set[str] = set()
        for node in self.nodes:
            if node.node_id in node_ids:
                raise ValueError(f"Duplicate node_id detected in KnowledgeGraph: '{node.node_id}'.")
            node_ids.add(node.node_id)

        for edge in self.edges:
            if edge.source_node_id not in node_ids:
                raise ValueError(
                    f"Edge '{edge.edge_id}' references unknown source_node_id '{edge.source_node_id}'."
                )
            if edge.target_node_id not in node_ids:
                raise ValueError(
                    f"Edge '{edge.edge_id}' references unknown target_node_id '{edge.target_node_id}'."
                )
            if edge.source_node_id == edge.target_node_id:
                raise ValueError(
                    f"Edge '{edge.edge_id}' forms an unsupported self-loop on '{edge.source_node_id}'."
                )
        return self

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize the knowledge graph into a JSON-compatible dictionary for Member 3."""
        return self.model_dump(mode="json")


class EvidenceType(str, Enum):
    """Classification of grounded evidence items in gap analysis."""

    SUPPORTING = "SUPPORTING"
    CONTRADICTORY = "CONTRADICTORY"
    MISSING_EVIDENCE = "MISSING_EVIDENCE"


class EvidenceItem(BaseModel):
    """Traceable evidence record linked to a reviewed research document."""

    evidence_id: str = Field(..., min_length=1, description="Unique identifier for this evidence item.")
    statement: str = Field(..., min_length=1, description="Claim or finding statement.")
    evidence: str = Field(default="", description="Supporting or conflicting evidence passage.")
    source_document_id: str = Field(..., min_length=1, description="Source document identifier.")
    source_chunk_id: Optional[str] = Field(
        default=None,
        description="Source chunk identifier if available; None when citation metadata is missing.",
    )
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Page number if available; None when citation metadata is missing.",
    )
    evidence_type: EvidenceType = Field(..., description="Whether evidence is supporting, contradictory, or missing.")

    @field_validator("evidence_id", "statement", "source_document_id")
    @classmethod
    def _check_required_fields(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("evidence")
    @classmethod
    def _strip_evidence(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_chunk_id")
    @classmethod
    def _normalize_chunk_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class MethodologicalWeakness(BaseModel):
    """A documented methodological weakness grounded in one or more reviewed papers."""

    description: str = Field(..., min_length=1, description="Description of the methodological weakness.")
    affected_methodologies: list[str] = Field(
        default_factory=list,
        description="Names of methodologies exhibiting this weakness.",
    )
    supporting_document_ids: list[str] = Field(
        default_factory=list,
        description="Reviewed document IDs supporting this observation.",
    )
    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Grounded EvidenceItem IDs supporting this weakness.",
    )
    evidence_references: list[EvidenceReference] = Field(
        default_factory=list,
        description="Source references backing this weakness.",
    )

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("affected_methodologies", "supporting_document_ids", "supporting_evidence_ids")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))


class UnderexploredArea(BaseModel):
    """An underexplored research area qualified by the scope of reviewed papers."""

    area: str = Field(..., min_length=1, description="Short title of the underexplored area.")
    description: str = Field(..., min_length=1, description="What appears underexplored within the reviewed papers.")
    supporting_document_ids: list[str] = Field(
        default_factory=list,
        description="Reviewed document IDs pointing to this underexplored area.",
    )
    qualification: str = Field(
        ...,
        min_length=1,
        description="Explicit epistemic qualification noting the observation is scoped to the supplied papers.",
    )

    @field_validator("area", "description", "qualification")
    @classmethod
    def _check_required_text(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("supporting_document_ids")
    @classmethod
    def _clean_doc_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))


class PotentialResearchGap(BaseModel):
    """A qualified, evidence-backed potential research gap (never an absolute claim)."""

    gap_id: str = Field(..., min_length=1, description="Unique identifier for the potential gap.")
    title: str = Field(..., min_length=1, description="Concise title of the potential research gap.")
    description: str = Field(
        ...,
        min_length=1,
        description="What appears underexplored and why further research may be useful.",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Which limitations, contradictions, or missing evidence led to this observation.",
    )
    supporting_document_ids: list[str] = Field(
        default_factory=list,
        description="Reviewed document IDs supporting this potential gap.",
    )
    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Grounded EvidenceItem IDs backing this potential gap.",
    )
    related_limitations: list[str] = Field(
        default_factory=list,
        description="Limitations or contradictions motivating this potential gap.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence score in [0.0, 1.0].",
    )
    uncertainty: str = Field(
        ...,
        min_length=1,
        description="Explicit description of uncertainties, weak citations, or corpus limits.",
    )
    qualification: str = Field(
        ...,
        min_length=1,
        description="Explicit qualification stating this observation is bounded to the reviewed papers.",
    )

    @field_validator("gap_id", "title", "description", "rationale", "uncertainty", "qualification")
    @classmethod
    def _check_required_text(cls, value: str, info) -> str:
        return _validate_non_blank(value, info.field_name)

    @field_validator("supporting_document_ids", "supporting_evidence_ids", "related_limitations")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item and item.strip()))


class GapAnalysis(BaseModel):
    """Structured evidence and qualified research gap analysis across reviewed documents."""

    document_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of all reviewed documents included in the analysis.",
    )
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    contradictory_evidence: list[EvidenceItem] = Field(default_factory=list)
    recurring_limitations: list[RecurringLimitation] = Field(default_factory=list)
    methodological_weaknesses: list[MethodologicalWeakness] = Field(default_factory=list)
    underexplored_areas: list[UnderexploredArea] = Field(default_factory=list)
    potential_research_gaps: list[PotentialResearchGap] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
