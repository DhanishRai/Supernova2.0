"""Research Extraction Agent converting DocumentChunk batches into ExtractedKnowledge."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from member2_ai.agents.gemini_service import GeminiService, GeminiServiceError
from member2_ai.agents.schemas import (
    ChunkProcessingError,
    Concept,
    DocumentChunk,
    ExtractedKnowledge,
    Finding,
    Limitation,
    Methodology,
    SourceReference,
)
from member2_ai.prompts.extraction_prompt import (
    EXTRACTION_SYSTEM_PROMPT,
    format_chunks_for_extraction,
)

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_BATCH_CHARS = 12000
UNKNOWN_VALUE = "Unknown"


class _BatchConceptPayload(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    importance: Optional[str] = None
    source_chunk_ids: list[str] = Field(default_factory=list)


class _BatchMethodologyPayload(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    tools_or_datasets: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)


class _BatchFindingPayload(BaseModel):
    statement: str = Field(..., min_length=1)
    evidence: str = Field(default="")
    confidence: Optional[str] = None
    source_chunk_id: str = Field(default="")
    page: Optional[int] = Field(default=None, ge=0)


class _BatchLimitationPayload(BaseModel):
    description: str = Field(..., min_length=1)
    impact: Optional[str] = None
    source_chunk_ids: list[str] = Field(default_factory=list)


class _BatchExtractionResponse(BaseModel):
    """Structured JSON schema requested from Gemini for each chunk batch."""

    research_topic: str = Field(default=UNKNOWN_VALUE)
    research_problem: str = Field(default=UNKNOWN_VALUE)
    objectives: list[str] = Field(default_factory=list)
    concepts: list[_BatchConceptPayload] = Field(default_factory=list)
    methodologies: list[_BatchMethodologyPayload] = Field(default_factory=list)
    findings: list[_BatchFindingPayload] = Field(default_factory=list)
    limitations: list[_BatchLimitationPayload] = Field(default_factory=list)


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_meaningful_scalar(value: Optional[str]) -> bool:
    if value is None:
        return False
    cleaned = value.strip()
    return bool(cleaned) and cleaned.lower() not in {"unknown", "none", "n/a", "not specified"}


def _dedupe_refs(refs: Sequence[SourceReference]) -> list[SourceReference]:
    seen: set[tuple[str, str, Optional[int]]] = set()
    result: list[SourceReference] = []
    for ref in refs:
        key = (ref.document_id, ref.chunk_id, ref.page)
        if key not in seen:
            seen.add(key)
            result.append(ref)
    return result


class ExtractionAgent:
    """Converts batched DocumentChunk inputs into evidence-backed ExtractedKnowledge."""

    def __init__(
        self,
        gemini_service: GeminiService,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
        model: Optional[str] = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if max_batch_chars < 1:
            raise ValueError("max_batch_chars must be >= 1.")
        self._gemini = gemini_service
        self.batch_size = batch_size
        self.max_batch_chars = max_batch_chars
        self.model = model

    def _build_batches(self, chunks: Sequence[DocumentChunk]) -> list[list[DocumentChunk]]:
        batches: list[list[DocumentChunk]] = []
        current_batch: list[DocumentChunk] = []
        current_chars = 0

        for chunk in chunks:
            chunk_len = len(chunk.text)
            exceeds_count = len(current_batch) >= self.batch_size
            exceeds_chars = bool(current_batch) and (current_chars + chunk_len > self.max_batch_chars)
            if exceeds_count or exceeds_chars:
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(chunk)
            current_chars += chunk_len

        if current_batch:
            batches.append(current_batch)
        return batches

    @staticmethod
    def _resolve_chunk_refs(
        chunk_ids: Sequence[str],
        chunk_map: dict[str, DocumentChunk],
        *,
        quote: Optional[str] = None,
    ) -> tuple[list[str], list[SourceReference]]:
        valid_ids: list[str] = []
        refs: list[SourceReference] = []
        seen: set[str] = set()
        for raw_id in chunk_ids:
            cid = raw_id.strip()
            if cid and cid in chunk_map and cid not in seen:
                seen.add(cid)
                chunk = chunk_map[cid]
                valid_ids.append(cid)
                refs.append(
                    SourceReference(
                        document_id=chunk.document_id,
                        chunk_id=chunk.chunk_id,
                        page=chunk.page,
                        quote=quote,
                    )
                )
        return valid_ids, refs

    def _ground_batch_response(
        self,
        raw: _BatchExtractionResponse,
        batch_chunks: Sequence[DocumentChunk],
    ) -> tuple[
        Optional[str],
        Optional[str],
        list[str],
        list[Concept],
        list[Finding],
        list[Methodology],
        list[Limitation],
    ]:
        chunk_map = {chunk.chunk_id: chunk for chunk in batch_chunks}

        topic = raw.research_topic.strip() if _is_meaningful_scalar(raw.research_topic) else None
        problem = (
            raw.research_problem.strip() if _is_meaningful_scalar(raw.research_problem) else None
        )
        objectives = [obj.strip() for obj in raw.objectives if obj and obj.strip()]

        concepts: list[Concept] = []
        for item in raw.concepts:
            name = item.name.strip()
            description = item.description.strip()
            if not name or not description:
                continue
            valid_ids, refs = self._resolve_chunk_refs(item.source_chunk_ids, chunk_map)
            concepts.append(
                Concept(
                    name=name,
                    description=description,
                    importance=item.importance.strip() if item.importance and item.importance.strip() else None,
                    source_chunk_ids=valid_ids,
                    source_references=refs,
                )
            )

        findings: list[Finding] = []
        for item in raw.findings:
            statement = item.statement.strip()
            if not statement:
                continue
            evidence = item.evidence.strip()
            cid = item.source_chunk_id.strip()
            if cid and cid in chunk_map:
                src_chunk = chunk_map[cid]
                source_document_id = src_chunk.document_id
                source_chunk_id = src_chunk.chunk_id
                page = src_chunk.page
                refs = [
                    SourceReference(
                        document_id=source_document_id,
                        chunk_id=source_chunk_id,
                        page=page,
                        quote=evidence or None,
                    )
                ]
            else:
                # Never keep hallucinated chunk IDs or unverified page numbers.
                source_document_id = ""
                source_chunk_id = ""
                page = None
                refs = []

            findings.append(
                Finding(
                    statement=statement,
                    evidence=evidence,
                    confidence=item.confidence.strip() if item.confidence and item.confidence.strip() else None,
                    source_document_id=source_document_id,
                    page=page,
                    source_chunk_id=source_chunk_id,
                    source_references=refs,
                )
            )

        methodologies: list[Methodology] = []
        for item in raw.methodologies:
            name = item.name.strip()
            description = item.description.strip()
            if not name or not description:
                continue
            _, refs = self._resolve_chunk_refs(item.source_chunk_ids, chunk_map)
            tools = list(dict.fromkeys(t.strip() for t in item.tools_or_datasets if t and t.strip()))
            methodologies.append(
                Methodology(
                    name=name,
                    description=description,
                    tools_or_datasets=tools,
                    source_references=refs,
                )
            )

        limitations: list[Limitation] = []
        for item in raw.limitations:
            description = item.description.strip()
            if not description:
                continue
            _, refs = self._resolve_chunk_refs(item.source_chunk_ids, chunk_map)
            limitations.append(
                Limitation(
                    description=description,
                    impact=item.impact.strip() if item.impact and item.impact.strip() else None,
                    source_references=refs,
                )
            )

        return topic, problem, objectives, concepts, findings, methodologies, limitations

    def extract_document(self, chunks: Sequence[DocumentChunk]) -> ExtractedKnowledge:
        """Extract and merge structured knowledge for a single document's chunks."""
        if not chunks:
            raise ValueError("chunks must not be empty.")

        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise ValueError(
                "extract_document requires all chunks to share a single document_id; "
                f"got {sorted(document_ids)}."
            )

        document_id = chunks[0].document_id
        batches = self._build_batches(chunks)

        research_topic = UNKNOWN_VALUE
        research_problem = UNKNOWN_VALUE
        objectives_map: OrderedDict[str, str] = OrderedDict()
        concepts_map: OrderedDict[str, Concept] = OrderedDict()
        findings_map: OrderedDict[str, Finding] = OrderedDict()
        methodologies_map: OrderedDict[str, Methodology] = OrderedDict()
        limitations_map: OrderedDict[str, Limitation] = OrderedDict()
        processing_errors: list[ChunkProcessingError] = []

        for batch_index, batch in enumerate(batches):
            content = format_chunks_for_extraction(batch)
            try:
                raw_result = self._gemini.generate_json(
                    content,
                    _BatchExtractionResponse,
                    system_prompt=EXTRACTION_SYSTEM_PROMPT,
                    model=self.model,
                )
            except (GeminiServiceError, Exception) as exc:
                logger.warning(
                    "Extraction batch %d for document %s failed (%s): %s",
                    batch_index,
                    document_id,
                    type(exc).__name__,
                    exc,
                )
                for failed_chunk in batch:
                    processing_errors.append(
                        ChunkProcessingError(
                            document_id=failed_chunk.document_id,
                            chunk_id=failed_chunk.chunk_id,
                            page=failed_chunk.page,
                            batch_index=batch_index,
                            error_type=type(exc).__name__,
                            message=str(exc),
                        )
                    )
                continue

            topic, problem, objectives, concepts, findings, methodologies, limitations = (
                self._ground_batch_response(raw_result, batch)
            )

            if research_topic == UNKNOWN_VALUE and topic is not None:
                research_topic = topic
            if research_problem == UNKNOWN_VALUE and problem is not None:
                research_problem = problem

            for obj in objectives:
                objectives_map.setdefault(_normalize_key(obj), obj)

            for concept in concepts:
                key = _normalize_key(concept.name)
                if key not in concepts_map:
                    concepts_map[key] = concept
                else:
                    existing = concepts_map[key]
                    if len(concept.description) > len(existing.description):
                        existing.description = concept.description
                        existing.definition = concept.description
                    if not existing.importance and concept.importance:
                        existing.importance = concept.importance
                    existing.source_references = _dedupe_refs(
                        [*existing.source_references, *concept.source_references]
                    )
                    existing.source_chunk_ids = list(
                        dict.fromkeys([*existing.source_chunk_ids, *concept.source_chunk_ids])
                    )

            for finding in findings:
                key = _normalize_key(finding.statement)
                if key not in findings_map:
                    findings_map[key] = finding
                else:
                    existing = findings_map[key]
                    if not existing.evidence and finding.evidence:
                        existing.evidence = finding.evidence
                    if not existing.source_chunk_id and finding.source_chunk_id:
                        existing.source_document_id = finding.source_document_id
                        existing.source_chunk_id = finding.source_chunk_id
                        existing.page = finding.page
                    if not existing.confidence and finding.confidence:
                        existing.confidence = finding.confidence
                    existing.source_references = _dedupe_refs(
                        [*existing.source_references, *finding.source_references]
                    )

            for method in methodologies:
                key = _normalize_key(method.name)
                if key not in methodologies_map:
                    methodologies_map[key] = method
                else:
                    existing = methodologies_map[key]
                    if len(method.description) > len(existing.description):
                        existing.description = method.description
                    existing.tools_or_datasets = list(
                        dict.fromkeys([*existing.tools_or_datasets, *method.tools_or_datasets])
                    )
                    existing.source_references = _dedupe_refs(
                        [*existing.source_references, *method.source_references]
                    )

            for limitation in limitations:
                key = _normalize_key(limitation.description)
                if key not in limitations_map:
                    limitations_map[key] = limitation
                else:
                    existing = limitations_map[key]
                    if not existing.impact and limitation.impact:
                        existing.impact = limitation.impact
                    existing.source_references = _dedupe_refs(
                        [*existing.source_references, *limitation.source_references]
                    )

        final_concepts = [
            concept.model_copy(update={"concept_id": f"concept-{idx}"})
            for idx, concept in enumerate(concepts_map.values(), start=1)
        ]
        final_findings = [
            finding.model_copy(update={"finding_id": f"finding-{idx}"})
            for idx, finding in enumerate(findings_map.values(), start=1)
        ]

        return ExtractedKnowledge(
            document_id=document_id,
            research_topic=research_topic,
            research_problem=research_problem,
            objectives=list(objectives_map.values()),
            concepts=final_concepts,
            findings=final_findings,
            methodologies=list(methodologies_map.values()),
            limitations=list(limitations_map.values()),
            processing_errors=processing_errors,
        )

    def extract(self, chunks: Sequence[DocumentChunk]) -> list[ExtractedKnowledge]:
        """Group chunks by document_id and extract document-level knowledge for each."""
        if not chunks:
            return []

        grouped: OrderedDict[str, list[DocumentChunk]] = OrderedDict()
        for chunk in chunks:
            grouped.setdefault(chunk.document_id, []).append(chunk)

        return [self.extract_document(doc_chunks) for doc_chunks in grouped.values()]
