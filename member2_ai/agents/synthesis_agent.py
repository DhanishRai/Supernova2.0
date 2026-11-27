"""Cross-Paper Synthesis Agent comparing ExtractedKnowledge across multiple documents."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from member2_ai.agents.gemini_service import GeminiService, GeminiServiceError
from member2_ai.agents.schemas import (
    CommonFinding,
    CommonTopic,
    ContradictoryFinding,
    DocumentContribution,
    EvidenceReference,
    ExtractedKnowledge,
    Finding,
    MethodologyComparison,
    RecurringLimitation,
    ResearchSynthesis,
    ResearchTrend,
    SynthesisCoverage,
    _dedupe_evidence_refs,
)
from member2_ai.prompts.synthesis_prompt import (
    HIERARCHICAL_MERGE_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    format_documents_for_synthesis,
    format_hierarchical_merge_input,
)

logger = logging.getLogger(__name__)

DEFAULT_SYNTHESIS_BATCH_SIZE = 4
DEFAULT_MAX_SYNTHESIS_CHARS = 24000


class _FindingRefPayload(BaseModel):
    document_id: str = Field(..., min_length=1)
    finding_id: str = Field(..., min_length=1)


class _BatchCommonTopicPayload(BaseModel):
    topic: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchCommonFindingPayload(BaseModel):
    description: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchContradictionPayload(BaseModel):
    description: str = Field(..., min_length=1)
    is_genuine_contradiction: bool = True
    contextual_differences: Optional[str] = None
    side_a_summary: str = Field(..., min_length=1)
    side_a_document_ids: list[str] = Field(default_factory=list)
    side_a_finding_refs: list[_FindingRefPayload] = Field(default_factory=list)
    side_b_summary: str = Field(..., min_length=1)
    side_b_document_ids: list[str] = Field(default_factory=list)
    side_b_finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchMethodologyComparisonPayload(BaseModel):
    methodology_name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    approach_differences: Optional[str] = None
    supporting_document_ids: list[str] = Field(default_factory=list)
    finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchRecurringLimitationPayload(BaseModel):
    description: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchResearchTrendPayload(BaseModel):
    trend: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    supporting_document_ids: list[str] = Field(default_factory=list)
    finding_refs: list[_FindingRefPayload] = Field(default_factory=list)


class _BatchSynthesisResponse(BaseModel):
    common_topics: list[_BatchCommonTopicPayload] = Field(default_factory=list)
    common_findings: list[_BatchCommonFindingPayload] = Field(default_factory=list)
    contradictory_findings: list[_BatchContradictionPayload] = Field(default_factory=list)
    methodology_comparisons: list[_BatchMethodologyComparisonPayload] = Field(default_factory=list)
    recurring_limitations: list[_BatchRecurringLimitationPayload] = Field(default_factory=list)
    research_trends: list[_BatchResearchTrendPayload] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _has_missing_source_references(doc: ExtractedKnowledge) -> bool:
    for finding in doc.findings:
        has_chunk = bool(finding.source_chunk_id) or any(
            ref.chunk_id for ref in finding.source_references
        )
        has_page = finding.page is not None or any(
            ref.page is not None for ref in finding.source_references
        )
        if not has_chunk or not has_page:
            return True
    return False


def _build_evidence_reference(document_id: str, finding: Finding) -> EvidenceReference:
    primary_ref = finding.source_references[0] if finding.source_references else None
    chunk_id = finding.source_chunk_id or (primary_ref.chunk_id if primary_ref else None)
    page = finding.page if finding.page is not None else (primary_ref.page if primary_ref else None)
    quote = finding.evidence or (primary_ref.quote if primary_ref else None)
    return EvidenceReference(
        document_id=document_id,
        finding_id=finding.finding_id,
        chunk_id=chunk_id,
        page=page,
        quote=quote,
    )


class SynthesisAgent:
    """Compares ExtractedKnowledge across papers into a grounded ResearchSynthesis."""

    def __init__(
        self,
        gemini_service: GeminiService,
        *,
        batch_size: int = DEFAULT_SYNTHESIS_BATCH_SIZE,
        max_batch_chars: int = DEFAULT_MAX_SYNTHESIS_CHARS,
        model: Optional[str] = None,
    ) -> None:
        if batch_size < 2:
            raise ValueError("batch_size must be >= 2 for cross-paper comparison.")
        if max_batch_chars < 1:
            raise ValueError("max_batch_chars must be >= 1.")
        self._gemini = gemini_service
        self.batch_size = batch_size
        self.max_batch_chars = max_batch_chars
        self.model = model

    def _build_batches(
        self, documents: Sequence[ExtractedKnowledge]
    ) -> list[list[ExtractedKnowledge]]:
        batches: list[list[ExtractedKnowledge]] = []
        current: list[ExtractedKnowledge] = []
        current_chars = 0

        for doc in documents:
            doc_size = len(doc.model_dump_json())
            exceeds_count = len(current) >= self.batch_size
            exceeds_chars = bool(current) and (current_chars + doc_size > self.max_batch_chars)
            if exceeds_count or exceeds_chars:
                batches.append(current)
                current = []
                current_chars = 0
            current.append(doc)
            current_chars += doc_size

        if current:
            batches.append(current)

        # Avoid leaving a lone trailing document unable to compare within its batch.
        if len(batches) > 1 and len(batches[-1]) == 1 and len(batches[-2]) >= 2:
            last_doc = batches[-1].pop()
            batches[-2].append(last_doc)
            batches.pop()
        return batches

    @staticmethod
    def _index_documents(
        documents: Sequence[ExtractedKnowledge],
    ) -> tuple[dict[str, ExtractedKnowledge], dict[tuple[str, str], Finding]]:
        doc_map: dict[str, ExtractedKnowledge] = {}
        finding_map: dict[tuple[str, str], Finding] = {}
        for doc in documents:
            doc_map[doc.document_id] = doc
            for finding in doc.findings:
                finding_map[(doc.document_id, finding.finding_id)] = finding
        return doc_map, finding_map

    @staticmethod
    def _resolve_refs(
        raw_doc_ids: Sequence[str],
        raw_finding_refs: Sequence[_FindingRefPayload],
        doc_map: dict[str, ExtractedKnowledge],
        finding_map: dict[tuple[str, str], Finding],
    ) -> tuple[list[str], list[str], list[EvidenceReference]]:
        doc_ids: list[str] = []
        finding_ids: list[str] = []
        evidence_refs: list[EvidenceReference] = []

        for ref in raw_finding_refs:
            key = (ref.document_id.strip(), ref.finding_id.strip())
            finding = finding_map.get(key)
            if finding is None:
                continue
            doc_ids.append(key[0])
            finding_ids.append(finding.finding_id)
            evidence_refs.append(_build_evidence_reference(key[0], finding))

        for raw_doc_id in raw_doc_ids:
            doc_id = raw_doc_id.strip()
            if doc_id in doc_map:
                doc_ids.append(doc_id)

        return (
            list(dict.fromkeys(doc_ids)),
            list(dict.fromkeys(finding_ids)),
            _dedupe_evidence_refs(evidence_refs),
        )

    def _ground_synthesis_response(
        self,
        raw: _BatchSynthesisResponse,
        doc_map: dict[str, ExtractedKnowledge],
        finding_map: dict[tuple[str, str], Finding],
    ) -> tuple[
        list[CommonTopic],
        list[CommonFinding],
        list[ContradictoryFinding],
        list[MethodologyComparison],
        list[RecurringLimitation],
        list[ResearchTrend],
        list[str],
    ]:
        extra_uncertainties: list[str] = [u.strip() for u in raw.uncertainties if u and u.strip()]

        common_topics: list[CommonTopic] = []
        for item in raw.common_topics:
            topic = item.topic.strip()
            desc = item.description.strip()
            if not topic or not desc:
                continue
            doc_ids, finding_ids, refs = self._resolve_refs(
                item.supporting_document_ids, item.finding_refs, doc_map, finding_map
            )
            if len(doc_ids) < 2:
                continue
            common_topics.append(
                CommonTopic(
                    topic=topic,
                    description=desc,
                    supporting_document_ids=doc_ids,
                    supporting_finding_ids=finding_ids,
                    evidence_references=refs,
                )
            )

        common_findings: list[CommonFinding] = []
        for item in raw.common_findings:
            desc = item.description.strip()
            if not desc:
                continue
            doc_ids, finding_ids, refs = self._resolve_refs(
                item.supporting_document_ids, item.finding_refs, doc_map, finding_map
            )
            if len(doc_ids) < 2:
                extra_uncertainties.append(
                    f"Rejected single-source or ungrounded agreement claim: '{desc}'."
                )
                continue
            common_findings.append(
                CommonFinding(
                    description=desc,
                    supporting_document_ids=doc_ids,
                    supporting_finding_ids=finding_ids,
                    evidence_references=refs,
                )
            )

        contradictions: list[ContradictoryFinding] = []
        for item in raw.contradictory_findings:
            desc = item.description.strip()
            side_a_summary = item.side_a_summary.strip()
            side_b_summary = item.side_b_summary.strip()
            if not desc or not side_a_summary or not side_b_summary:
                continue
            a_docs, a_fids, a_refs = self._resolve_refs(
                item.side_a_document_ids, item.side_a_finding_refs, doc_map, finding_map
            )
            b_docs, b_fids, b_refs = self._resolve_refs(
                item.side_b_document_ids, item.side_b_finding_refs, doc_map, finding_map
            )
            combined_docs = list(dict.fromkeys([*a_docs, *b_docs]))
            if len(combined_docs) < 2 or not a_docs or not b_docs:
                continue
            contradictions.append(
                ContradictoryFinding(
                    description=desc,
                    is_genuine_contradiction=item.is_genuine_contradiction,
                    contextual_differences=(
                        item.contextual_differences.strip()
                        if item.contextual_differences and item.contextual_differences.strip()
                        else None
                    ),
                    side_a_summary=side_a_summary,
                    side_a_document_ids=a_docs,
                    side_a_finding_ids=a_fids,
                    side_a_evidence_references=a_refs,
                    side_b_summary=side_b_summary,
                    side_b_document_ids=b_docs,
                    side_b_finding_ids=b_fids,
                    side_b_evidence_references=b_refs,
                )
            )

        methodology_comparisons: list[MethodologyComparison] = []
        for item in raw.methodology_comparisons:
            name = item.methodology_name.strip()
            desc = item.description.strip()
            if not name or not desc:
                continue
            doc_ids, finding_ids, refs = self._resolve_refs(
                item.supporting_document_ids, item.finding_refs, doc_map, finding_map
            )
            if not doc_ids:
                continue
            methodology_comparisons.append(
                MethodologyComparison(
                    methodology_name=name,
                    description=desc,
                    approach_differences=(
                        item.approach_differences.strip()
                        if item.approach_differences and item.approach_differences.strip()
                        else None
                    ),
                    supporting_document_ids=doc_ids,
                    supporting_finding_ids=finding_ids,
                    evidence_references=refs,
                )
            )

        recurring_limitations: list[RecurringLimitation] = []
        for item in raw.recurring_limitations:
            desc = item.description.strip()
            if not desc:
                continue
            doc_ids, finding_ids, refs = self._resolve_refs(
                item.supporting_document_ids, item.finding_refs, doc_map, finding_map
            )
            if len(doc_ids) < 2:
                continue
            recurring_limitations.append(
                RecurringLimitation(
                    description=desc,
                    supporting_document_ids=doc_ids,
                    supporting_finding_ids=finding_ids,
                    evidence_references=refs,
                )
            )

        research_trends: list[ResearchTrend] = []
        for item in raw.research_trends:
            trend = item.trend.strip()
            desc = item.description.strip()
            if not trend or not desc:
                continue
            doc_ids, finding_ids, refs = self._resolve_refs(
                item.supporting_document_ids, item.finding_refs, doc_map, finding_map
            )
            if not doc_ids:
                continue
            research_trends.append(
                ResearchTrend(
                    trend=trend,
                    description=desc,
                    supporting_document_ids=doc_ids,
                    supporting_finding_ids=finding_ids,
                    evidence_references=refs,
                )
            )

        return (
            common_topics,
            common_findings,
            contradictions,
            methodology_comparisons,
            recurring_limitations,
            research_trends,
            list(dict.fromkeys(extra_uncertainties)),
        )

    @staticmethod
    def _merge_grounded_batches(
        batch_outputs: Sequence[tuple[
            list[CommonTopic],
            list[CommonFinding],
            list[ContradictoryFinding],
            list[MethodologyComparison],
            list[RecurringLimitation],
            list[ResearchTrend],
            list[str],
        ]],
    ) -> tuple[
        list[CommonTopic],
        list[CommonFinding],
        list[ContradictoryFinding],
        list[MethodologyComparison],
        list[RecurringLimitation],
        list[ResearchTrend],
        list[str],
    ]:
        topics_map: OrderedDict[str, CommonTopic] = OrderedDict()
        findings_map: OrderedDict[str, CommonFinding] = OrderedDict()
        contradictions_map: OrderedDict[str, ContradictoryFinding] = OrderedDict()
        methods_map: OrderedDict[str, MethodologyComparison] = OrderedDict()
        limitations_map: OrderedDict[str, RecurringLimitation] = OrderedDict()
        trends_map: OrderedDict[str, ResearchTrend] = OrderedDict()
        uncertainties: list[str] = []

        for topics, findings, contradictions, methods, limitations, trends, batch_uncertainties in batch_outputs:
            uncertainties.extend(batch_uncertainties)
            for item in topics:
                topics_map.setdefault(_normalize_key(item.topic), item)
            for item in findings:
                findings_map.setdefault(_normalize_key(item.description), item)
            for item in contradictions:
                contradictions_map.setdefault(_normalize_key(item.description), item)
            for item in methods:
                methods_map.setdefault(_normalize_key(item.methodology_name), item)
            for item in limitations:
                limitations_map.setdefault(_normalize_key(item.description), item)
            for item in trends:
                trends_map.setdefault(_normalize_key(item.trend), item)

        return (
            list(topics_map.values()),
            list(findings_map.values()),
            list(contradictions_map.values()),
            list(methods_map.values()),
            list(limitations_map.values()),
            list(trends_map.values()),
            list(dict.fromkeys(uncertainties)),
        )

    def synthesize(self, documents: Sequence[ExtractedKnowledge]) -> ResearchSynthesis:
        """Synthesize extracted knowledge across one or more research documents."""
        if not documents:
            return ResearchSynthesis(
                document_ids=[],
                coverage=SynthesisCoverage(total_documents_supplied=0),
                uncertainties=["No documents were supplied for synthesis."],
            )

        # Deduplicate documents by document_id while preserving order.
        unique_docs_map: OrderedDict[str, ExtractedKnowledge] = OrderedDict()
        for doc in documents:
            if doc.document_id not in unique_docs_map:
                unique_docs_map[doc.document_id] = doc
        unique_docs = list(unique_docs_map.values())
        document_ids = [doc.document_id for doc in unique_docs]

        uncertainties: list[str] = []
        contributions_by_id: OrderedDict[str, DocumentContribution] = OrderedDict()
        for doc in unique_docs:
            missing_refs = _has_missing_source_references(doc)
            if missing_refs:
                uncertainties.append(
                    f"Document '{doc.document_id}' contains findings with missing chunk or page source references."
                )
            contributions_by_id[doc.document_id] = DocumentContribution(
                document_id=doc.document_id,
                findings_count=len(doc.findings),
                concepts_count=len(doc.concepts),
                methodologies_count=len(doc.methodologies),
                limitations_count=len(doc.limitations),
                has_missing_source_references=missing_refs,
                included_in_synthesis=True,
                batch_index=0,
            )

        if len(unique_docs) == 1:
            uncertainties.append(
                "Only one document was supplied; cross-paper agreement, contradictions, and recurring limitations require at least two documents."
            )
            return ResearchSynthesis(
                document_ids=document_ids,
                coverage=SynthesisCoverage(
                    total_documents_supplied=1,
                    synthesized_document_ids=list(document_ids),
                    omitted_document_ids=[],
                    document_contributions=list(contributions_by_id.values()),
                    total_batches=0,
                    failed_batches=0,
                ),
                uncertainties=list(dict.fromkeys(uncertainties)),
            )

        doc_map, finding_map = self._index_documents(unique_docs)
        batches = self._build_batches(unique_docs)
        failed_batches = 0
        synthesized_doc_ids: list[str] = []
        omitted_doc_ids: list[str] = []
        successful_batch_payloads: list[tuple[list[ExtractedKnowledge], _BatchSynthesisResponse]] = []

        for batch_index, batch_docs in enumerate(batches):
            for doc in batch_docs:
                contributions_by_id[doc.document_id].batch_index = batch_index

            prompt_content = format_documents_for_synthesis(batch_docs)
            try:
                raw_batch = self._gemini.generate_json(
                    prompt_content,
                    _BatchSynthesisResponse,
                    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                    model=self.model,
                )
            except (GeminiServiceError, Exception) as exc:
                failed_batches += 1
                batch_doc_ids = [d.document_id for d in batch_docs]
                logger.warning(
                    "Synthesis batch %d failed for documents %s (%s): %s",
                    batch_index,
                    batch_doc_ids,
                    type(exc).__name__,
                    exc,
                )
                for doc in batch_docs:
                    contributions_by_id[doc.document_id].included_in_synthesis = False
                    omitted_doc_ids.append(doc.document_id)
                uncertainties.append(
                    f"Synthesis batch {batch_index} failed ({type(exc).__name__}) for documents {batch_doc_ids}: {exc}"
                )
                continue

            synthesized_doc_ids.extend(d.document_id for d in batch_docs)
            successful_batch_payloads.append((batch_docs, raw_batch))

        if not successful_batch_payloads:
            return ResearchSynthesis(
                document_ids=document_ids,
                coverage=SynthesisCoverage(
                    total_documents_supplied=len(unique_docs),
                    synthesized_document_ids=[],
                    omitted_document_ids=omitted_doc_ids,
                    document_contributions=list(contributions_by_id.values()),
                    total_batches=len(batches),
                    failed_batches=failed_batches,
                ),
                uncertainties=list(dict.fromkeys(uncertainties)),
            )

        if len(successful_batch_payloads) == 1:
            batch_docs, raw_batch = successful_batch_payloads[0]
            batch_doc_map, batch_finding_map = self._index_documents(batch_docs)
            (
                common_topics,
                common_findings,
                contradictions,
                methodologies,
                limitations,
                trends,
                model_uncertainties,
            ) = self._ground_synthesis_response(raw_batch, batch_doc_map, batch_finding_map)
            uncertainties.extend(model_uncertainties)
        else:
            included_docs = [
                doc for batch_docs, _ in successful_batch_payloads for doc in batch_docs
            ]
            included_doc_map, included_finding_map = self._index_documents(included_docs)
            merge_input = format_hierarchical_merge_input(
                [raw.model_dump() for _, raw in successful_batch_payloads],
                included_docs,
            )
            try:
                merged_raw = self._gemini.generate_json(
                    merge_input,
                    _BatchSynthesisResponse,
                    system_prompt=HIERARCHICAL_MERGE_SYSTEM_PROMPT,
                    model=self.model,
                )
                (
                    common_topics,
                    common_findings,
                    contradictions,
                    methodologies,
                    limitations,
                    trends,
                    model_uncertainties,
                ) = self._ground_synthesis_response(
                    merged_raw, included_doc_map, included_finding_map
                )
                uncertainties.extend(model_uncertainties)
            except (GeminiServiceError, Exception) as exc:
                logger.warning(
                    "Hierarchical merge failed (%s); falling back to per-batch grounded results: %s",
                    type(exc).__name__,
                    exc,
                )
                uncertainties.append(
                    f"Hierarchical merge step failed ({type(exc).__name__}); returning merged per-batch results: {exc}"
                )
                grounded_batches = [
                    self._ground_synthesis_response(raw, *self._index_documents(b_docs))
                    for b_docs, raw in successful_batch_payloads
                ]
                (
                    common_topics,
                    common_findings,
                    contradictions,
                    methodologies,
                    limitations,
                    trends,
                    model_uncertainties,
                ) = self._merge_grounded_batches(grounded_batches)
                uncertainties.extend(model_uncertainties)

        return ResearchSynthesis(
            document_ids=document_ids,
            common_topics=common_topics,
            common_findings=common_findings,
            contradictory_findings=contradictions,
            methodology_comparisons=methodologies,
            recurring_limitations=limitations,
            research_trends=trends,
            coverage=SynthesisCoverage(
                total_documents_supplied=len(unique_docs),
                synthesized_document_ids=synthesized_doc_ids,
                omitted_document_ids=omitted_doc_ids,
                document_contributions=list(contributions_by_id.values()),
                total_batches=len(batches),
                failed_batches=failed_batches,
            ),
            uncertainties=list(dict.fromkeys(uncertainties)),
        )
