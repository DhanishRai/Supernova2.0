"""Evidence and Research Gap Analysis Agent."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from member2_ai.agents.gemini_service import GeminiService, GeminiServiceError
from member2_ai.agents.schemas import (
    EvidenceItem,
    EvidenceReference,
    EvidenceType,
    ExtractedKnowledge,
    GapAnalysis,
    KnowledgeGraph,
    MethodologicalWeakness,
    PotentialResearchGap,
    RecurringLimitation,
    RelationshipType,
    ResearchSynthesis,
    UnderexploredArea,
)
from member2_ai.prompts.gap_analysis_prompt import (
    GAP_ANALYSIS_SYSTEM_PROMPT,
    format_gap_analysis_context,
)

logger = logging.getLogger(__name__)

_ABSOLUTE_CLAIM_PATTERNS = (
    re.compile(r"\bno research exists\b", re.IGNORECASE),
    re.compile(r"\bnever been studied\b", re.IGNORECASE),
    re.compile(r"\bcompletely unexplored in literature\b", re.IGNORECASE),
    re.compile(r"\bdefinitively proves?\b", re.IGNORECASE),
)


class _MethodologicalWeaknessPayload(BaseModel):
    description: str = Field(..., min_length=1)
    affected_methodologies: list[str] = Field(default_factory=list)
    supporting_document_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)


class _UnderexploredAreaPayload(BaseModel):
    area: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    qualification: str = Field(default="")


class _PotentialGapPayload(BaseModel):
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    related_limitations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty: str = Field(default="")
    qualification: str = Field(default="")


class _GapAnalysisLLMResponse(BaseModel):
    methodological_weaknesses: list[_MethodologicalWeaknessPayload] = Field(default_factory=list)
    underexplored_areas: list[_UnderexploredAreaPayload] = Field(default_factory=list)
    potential_research_gaps: list[_PotentialGapPayload] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sanitize_absolute_phrasing(text: str) -> str:
    cleaned = text.strip()
    replacements = [
        (r"\bno research exists\b", "no research was observed within the reviewed papers"),
        (r"\bnever been studied\b", "was not reported in the reviewed papers"),
        (r"\bcompletely unexplored in literature\b", "appears underexplored within the reviewed papers"),
        (r"\bdefinitively proves?\b", "suggests within the reviewed papers"),
    ]
    for pattern, replacement in replacements:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return cleaned


def _build_corpus_qualification(raw_qualification: str, doc_ids: Sequence[str]) -> str:
    doc_list = ", ".join(doc_ids)
    default_scope = (
        f"Scoped strictly to the {len(doc_ids)} reviewed paper(s) ({doc_list}); "
        "absence or limited coverage in this subset does not imply that no external research exists."
    )
    cleaned = _sanitize_absolute_phrasing(raw_qualification)
    if not cleaned:
        return default_scope
    lower = cleaned.lower()
    if any(token in lower for token in ("reviewed", "supplied", "subset", "corpus", "does not")):
        return cleaned
    return f"{cleaned} ({default_scope})"


class GapAnalysisAgent:
    """Analyzes evidence across papers to surface qualified research gaps and weaknesses."""

    def __init__(
        self,
        gemini_service: GeminiService,
        *,
        model: Optional[str] = None,
    ) -> None:
        self._gemini = gemini_service
        self.model = model

    @staticmethod
    def _collect_evidence_items(
        documents: Sequence[ExtractedKnowledge],
        synthesis: Optional[ResearchSynthesis],
        knowledge_graph: Optional[KnowledgeGraph],
    ) -> tuple[list[EvidenceItem], list[EvidenceItem], list[str]]:
        contradictory_keys: set[tuple[str, str]] = set()
        uncertainties: list[str] = []

        if synthesis is not None:
            for contradiction in synthesis.contradictory_findings:
                if contradiction.is_genuine_contradiction:
                    for ref in contradiction.evidence_references:
                        if ref.finding_id:
                            contradictory_keys.add((ref.document_id, ref.finding_id))
                else:
                    uncertainties.append(
                        f"Non-contradictory divergence noted ({contradiction.description}): "
                        f"{contradiction.contextual_differences or 'contextual or methodological differences'}."
                    )

        if knowledge_graph is not None:
            for edge in knowledge_graph.edges:
                if edge.relationship_type == RelationshipType.CONTRADICTS:
                    for node_id in (edge.source_node_id, edge.target_node_id):
                        if node_id.startswith("finding:"):
                            parts = node_id.split(":", 2)
                            if len(parts) == 3:
                                contradictory_keys.add((parts[1], parts[2]))

        supporting: list[EvidenceItem] = []
        contradictory: list[EvidenceItem] = []
        counter = 0

        for doc in documents:
            if not doc.findings:
                uncertainties.append(
                    f"Document '{doc.document_id}' contains no extracted findings (missing evidence)."
                )
            for finding in doc.findings:
                counter += 1
                evidence_id = f"ev-{counter}"
                primary_ref = finding.source_references[0] if finding.source_references else None
                chunk_id = finding.source_chunk_id or (primary_ref.chunk_id if primary_ref else None)
                page = finding.page if finding.page is not None else (primary_ref.page if primary_ref else None)
                evidence_text = finding.evidence.strip()

                key = (doc.document_id, finding.finding_id)
                if key in contradictory_keys:
                    ev_type = EvidenceType.CONTRADICTORY
                elif not evidence_text and chunk_id is None and page is None:
                    ev_type = EvidenceType.MISSING_EVIDENCE
                else:
                    ev_type = EvidenceType.SUPPORTING

                if not evidence_text or chunk_id is None or page is None:
                    uncertainties.append(
                        f"Evidence '{evidence_id}' from '{doc.document_id}' has incomplete citation or evidence text "
                        f"(chunk_id={chunk_id!r}, page={page!r})."
                    )

                item = EvidenceItem(
                    evidence_id=evidence_id,
                    statement=finding.statement,
                    evidence=evidence_text,
                    source_document_id=doc.document_id,
                    source_chunk_id=chunk_id,
                    page=page,
                    evidence_type=ev_type,
                )
                if ev_type == EvidenceType.CONTRADICTORY:
                    contradictory.append(item)
                else:
                    supporting.append(item)

        return supporting, contradictory, list(dict.fromkeys(uncertainties))

    @staticmethod
    def _collect_recurring_limitations(
        documents: Sequence[ExtractedKnowledge],
        synthesis: Optional[ResearchSynthesis],
    ) -> list[RecurringLimitation]:
        merged: OrderedDict[str, RecurringLimitation] = OrderedDict()

        if synthesis is not None:
            for lim in synthesis.recurring_limitations:
                merged[_normalize_key(lim.description)] = lim

        # Deterministically detect repeated limitations across >= 2 documents
        lim_buckets: OrderedDict[str, dict] = OrderedDict()
        for doc in documents:
            for lim in doc.limitations:
                key = _normalize_key(lim.description)
                bucket = lim_buckets.setdefault(
                    key,
                    {
                        "description": lim.description.strip(),
                        "doc_ids": [],
                        "refs": [],
                    },
                )
                bucket["doc_ids"].append(doc.document_id)
                for ref in lim.source_references:
                    bucket["refs"].append(
                        EvidenceReference(
                            document_id=ref.document_id,
                            chunk_id=ref.chunk_id,
                            page=ref.page,
                            quote=ref.quote,
                        )
                    )

        for key, bucket in lim_buckets.items():
            unique_docs = list(dict.fromkeys(bucket["doc_ids"]))
            if len(unique_docs) >= 2 and key not in merged:
                merged[key] = RecurringLimitation(
                    description=bucket["description"],
                    supporting_document_ids=unique_docs,
                    supporting_finding_ids=[],
                    evidence_references=bucket["refs"],
                )

        return list(merged.values())

    def analyze(
        self,
        extracted_documents: Sequence[ExtractedKnowledge],
        *,
        synthesis: Optional[ResearchSynthesis] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
    ) -> GapAnalysis:
        """Analyze evidence, limitations, and qualified research gaps across papers."""
        if not extracted_documents:
            return GapAnalysis(
                document_ids=[],
                uncertainties=[
                    "No extracted documents were supplied; no evidence or research gaps can be inferred."
                ],
            )

        doc_ids = list(dict.fromkeys(doc.document_id for doc in extracted_documents))
        valid_doc_set = set(doc_ids)

        supporting_evidence, contradictory_evidence, deterministic_uncertainties = (
            self._collect_evidence_items(extracted_documents, synthesis, knowledge_graph)
        )
        all_evidence = [*supporting_evidence, *contradictory_evidence]
        evidence_by_id = {item.evidence_id: item for item in all_evidence}

        recurring_limitations = self._collect_recurring_limitations(extracted_documents, synthesis)

        if len(doc_ids) < 2:
            deterministic_uncertainties.append(
                "Incomplete research collection: fewer than two documents were supplied; "
                "observations cannot establish broader field consensus or multi-paper gaps."
            )
        if synthesis is not None:
            deterministic_uncertainties.extend(synthesis.uncertainties)

        prompt_content = format_gap_analysis_context(
            extracted_documents,
            all_evidence,
            recurring_limitations,
            synthesis=synthesis,
            knowledge_graph=knowledge_graph,
        )

        try:
            raw = self._gemini.generate_json(
                prompt_content,
                _GapAnalysisLLMResponse,
                system_prompt=GAP_ANALYSIS_SYSTEM_PROMPT,
                model=self.model,
            )
        except (GeminiServiceError, Exception) as exc:
            logger.warning("Gemini gap analysis call failed (%s): %s", type(exc).__name__, exc)
            deterministic_uncertainties.append(
                f"Gap synthesis LLM call failed ({type(exc).__name__}); returning deterministic evidence and limitations only: {exc}"
            )
            return GapAnalysis(
                document_ids=doc_ids,
                supporting_evidence=supporting_evidence,
                contradictory_evidence=contradictory_evidence,
                recurring_limitations=recurring_limitations,
                uncertainties=list(dict.fromkeys(deterministic_uncertainties)),
            )

        weaknesses: list[MethodologicalWeakness] = []
        for item in raw.methodological_weaknesses:
            grounded_docs = list(
                dict.fromkeys(d.strip() for d in item.supporting_document_ids if d and d.strip() in valid_doc_set)
            )
            grounded_ev_ids = list(
                dict.fromkeys(eid.strip() for eid in item.supporting_evidence_ids if eid and eid.strip() in evidence_by_id)
            )
            if not grounded_docs and not grounded_ev_ids:
                continue
            if not grounded_docs:
                grounded_docs = list(
                    dict.fromkeys(evidence_by_id[eid].source_document_id for eid in grounded_ev_ids)
                )
            ev_refs = [
                EvidenceReference(
                    document_id=evidence_by_id[eid].source_document_id,
                    chunk_id=evidence_by_id[eid].source_chunk_id,
                    page=evidence_by_id[eid].page,
                    quote=evidence_by_id[eid].evidence or None,
                )
                for eid in grounded_ev_ids
            ]
            weaknesses.append(
                MethodologicalWeakness(
                    description=item.description.strip(),
                    affected_methodologies=item.affected_methodologies,
                    supporting_document_ids=grounded_docs,
                    supporting_evidence_ids=grounded_ev_ids,
                    evidence_references=ev_refs,
                )
            )

        underexplored_areas: list[UnderexploredArea] = []
        for item in raw.underexplored_areas:
            grounded_docs = list(
                dict.fromkeys(d.strip() for d in item.supporting_document_ids if d and d.strip() in valid_doc_set)
            )
            if not grounded_docs:
                continue
            underexplored_areas.append(
                UnderexploredArea(
                    area=_sanitize_absolute_phrasing(item.area),
                    description=_sanitize_absolute_phrasing(item.description),
                    supporting_document_ids=grounded_docs,
                    qualification=_build_corpus_qualification(item.qualification, grounded_docs),
                )
            )

        gaps: list[PotentialResearchGap] = []
        for idx, item in enumerate(raw.potential_research_gaps, start=1):
            grounded_docs = list(
                dict.fromkeys(d.strip() for d in item.supporting_document_ids if d and d.strip() in valid_doc_set)
            )
            grounded_ev_ids = list(
                dict.fromkeys(eid.strip() for eid in item.supporting_evidence_ids if eid and eid.strip() in evidence_by_id)
            )
            if not grounded_docs and grounded_ev_ids:
                grounded_docs = list(
                    dict.fromkeys(evidence_by_id[eid].source_document_id for eid in grounded_ev_ids)
                )
            if not grounded_docs:
                deterministic_uncertainties.append(
                    f"Rejected ungrounded potential gap '{item.title.strip()}' with no supporting reviewed documents."
                )
                continue

            has_weak_or_missing_citations = not grounded_ev_ids or any(
                evidence_by_id[eid].source_chunk_id is None
                or evidence_by_id[eid].page is None
                or not evidence_by_id[eid].evidence
                for eid in grounded_ev_ids
            )
            is_single_doc = len(grounded_docs) < 2

            calibrated_confidence = item.confidence
            uncertainty_notes: list[str] = []
            if item.uncertainty and item.uncertainty.strip():
                uncertainty_notes.append(_sanitize_absolute_phrasing(item.uncertainty))
            if has_weak_or_missing_citations:
                calibrated_confidence = min(calibrated_confidence, 0.55)
                uncertainty_notes.append(
                    "Confidence reduced due to weak evidence text or missing chunk/page citations in supporting items."
                )
            if is_single_doc:
                calibrated_confidence = min(calibrated_confidence, 0.55)
                uncertainty_notes.append(
                    "Observed in only a single reviewed document; broader prevalence across literature is uncertain."
                )
            if not uncertainty_notes:
                uncertainty_notes.append(
                    f"Based solely on {len(grounded_docs)} reviewed paper(s); external studies outside this corpus may address this gap."
                )

            gaps.append(
                PotentialResearchGap(
                    gap_id=f"gap-{idx}",
                    title=_sanitize_absolute_phrasing(item.title),
                    description=_sanitize_absolute_phrasing(item.description),
                    rationale=_sanitize_absolute_phrasing(item.rationale),
                    supporting_document_ids=grounded_docs,
                    supporting_evidence_ids=grounded_ev_ids,
                    related_limitations=item.related_limitations,
                    confidence=round(calibrated_confidence, 3),
                    uncertainty=" ".join(dict.fromkeys(uncertainty_notes)),
                    qualification=_build_corpus_qualification(item.qualification, grounded_docs),
                )
            )

        all_uncertainties = [
            *deterministic_uncertainties,
            *(u.strip() for u in raw.uncertainties if u and u.strip()),
        ]

        return GapAnalysis(
            document_ids=doc_ids,
            supporting_evidence=supporting_evidence,
            contradictory_evidence=contradictory_evidence,
            recurring_limitations=recurring_limitations,
            methodological_weaknesses=weaknesses,
            underexplored_areas=underexplored_areas,
            potential_research_gaps=gaps,
            uncertainties=list(dict.fromkeys(all_uncertainties)),
        )
