"""Evidence-Backed Knowledge Graph Agent producing Member 3 JSON-compatible graphs."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from member2_ai.agents.gemini_service import GeminiService, GeminiServiceError
from member2_ai.agents.schemas import (
    EvidenceReference,
    ExtractedKnowledge,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    NodeType,
    RelationshipType,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.prompts.graph_prompt import (
    GRAPH_RELATIONSHIP_SYSTEM_PROMPT,
    format_graph_context,
)

logger = logging.getLogger(__name__)


class _ProposedEdgePayload(BaseModel):
    source_node_id: str = Field(..., min_length=1)
    target_node_id: str = Field(..., min_length=1)
    relationship_type: RelationshipType
    evidence: str = Field(default="")
    source_document_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    page_references: list[int] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class _GraphRelationshipsResponse(BaseModel):
    relationships: list[_ProposedEdgePayload] = Field(default_factory=list)


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", _normalize_key(text)).strip("-")
    if not slug:
        slug = "item"
    if len(slug) <= max_len:
        return slug
    digest = hashlib.sha1(_normalize_key(text).encode("utf-8")).hexdigest()[:8]
    return f"{slug[: max_len - 9].rstrip('-')}-{digest}"


def _extract_provenance(
    refs: Sequence[SourceReference],
    default_doc_id: str,
) -> tuple[list[str], list[str], list[int]]:
    doc_ids = [default_doc_id]
    chunk_ids: list[str] = []
    pages: list[int] = []
    for ref in refs:
        if ref.document_id:
            doc_ids.append(ref.document_id)
        if ref.chunk_id:
            chunk_ids.append(ref.chunk_id)
        if ref.page is not None and ref.page >= 0:
            pages.append(ref.page)
    return (
        list(dict.fromkeys(doc_ids)),
        list(dict.fromkeys(chunk_ids)),
        list(dict.fromkeys(pages)),
    )


def _extract_evidence_refs_provenance(
    refs: Sequence[EvidenceReference],
    fallback_doc_ids: Sequence[str],
) -> tuple[list[str], list[str], list[int]]:
    doc_ids = [ref.document_id for ref in refs if ref.document_id]
    if not doc_ids:
        doc_ids = [d for d in fallback_doc_ids if d]
    chunk_ids = [ref.chunk_id for ref in refs if ref.chunk_id]
    pages = [ref.page for ref in refs if ref.page is not None and ref.page >= 0]
    return (
        list(dict.fromkeys(doc_ids)),
        list(dict.fromkeys(chunk_ids)),
        list(dict.fromkeys(pages)),
    )


class KnowledgeGraphAgent:
    """Converts extracted research knowledge and synthesis outputs into a validated KnowledgeGraph."""

    def __init__(
        self,
        gemini_service: GeminiService,
        *,
        model: Optional[str] = None,
    ) -> None:
        self._gemini = gemini_service
        self.model = model

    @staticmethod
    def _upsert_node(
        nodes_by_id: OrderedDict[str, GraphNode],
        dedupe_index: dict[tuple[NodeType, str], str],
        *,
        prefix: str,
        node_type: NodeType,
        label: str,
        description: str,
        source_document_ids: Sequence[str],
        explicit_id: Optional[str] = None,
    ) -> str:
        norm = _normalize_key(label)
        dedupe_key = (node_type, norm)
        if explicit_id is None and dedupe_key in dedupe_index:
            existing_id = dedupe_index[dedupe_key]
            existing = nodes_by_id[existing_id]
            existing.source_document_ids = list(
                dict.fromkeys([*existing.source_document_ids, *source_document_ids])
            )
            if len(description.strip()) > len(existing.description):
                existing.description = description.strip()
            return existing_id

        if explicit_id is not None:
            node_id = explicit_id
        else:
            candidate_id = f"{prefix}:{_slugify(label)}"
            if candidate_id in nodes_by_id:
                digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
                candidate_id = f"{candidate_id}-{digest}"
            node_id = candidate_id
            dedupe_index[dedupe_key] = node_id

        if node_id in nodes_by_id:
            existing = nodes_by_id[node_id]
            existing.source_document_ids = list(
                dict.fromkeys([*existing.source_document_ids, *source_document_ids])
            )
            if len(description.strip()) > len(existing.description):
                existing.description = description.strip()
        else:
            nodes_by_id[node_id] = GraphNode(
                node_id=node_id,
                node_type=node_type,
                label=label.strip(),
                description=description.strip(),
                source_document_ids=list(dict.fromkeys(source_document_ids)),
            )
        return node_id

    @staticmethod
    def _merge_or_add_edge(
        edges_by_key: OrderedDict[tuple[str, str, RelationshipType], GraphEdge],
        *,
        source_node_id: str,
        target_node_id: str,
        relationship_type: RelationshipType,
        evidence: str,
        source_document_ids: Sequence[str],
        source_chunk_ids: Sequence[str],
        page_references: Sequence[int],
        confidence: float,
    ) -> None:
        key = (source_node_id, target_node_id, relationship_type)
        if key not in edges_by_key:
            edges_by_key[key] = GraphEdge(
                edge_id=f"edge-{len(edges_by_key) + 1}",
                source_node_id=source_node_id,
                target_node_id=target_node_id,
                relationship_type=relationship_type,
                evidence=evidence.strip(),
                source_document_ids=list(dict.fromkeys(source_document_ids)),
                source_chunk_ids=list(dict.fromkeys(source_chunk_ids)),
                page_references=list(dict.fromkeys(page_references)),
                confidence=confidence,
            )
            return

        existing = edges_by_key[key]
        if len(evidence.strip()) > len(existing.evidence):
            existing.evidence = evidence.strip()
        existing.source_document_ids = list(
            dict.fromkeys([*existing.source_document_ids, *source_document_ids])
        )
        existing.source_chunk_ids = list(
            dict.fromkeys([*existing.source_chunk_ids, *source_chunk_ids])
        )
        existing.page_references = list(
            dict.fromkeys([*existing.page_references, *page_references])
        )
        existing.confidence = max(existing.confidence, confidence)

    def _build_deterministic_nodes_and_edges(
        self,
        documents: Sequence[ExtractedKnowledge],
        synthesis: Optional[ResearchSynthesis],
    ) -> tuple[
        OrderedDict[str, GraphNode],
        OrderedDict[tuple[str, str, RelationshipType], GraphEdge],
        dict[tuple[str, str], str],
        set[str],
        set[str],
        set[int],
    ]:
        nodes_by_id: OrderedDict[str, GraphNode] = OrderedDict()
        dedupe_index: dict[tuple[NodeType, str], str] = {}
        edges_by_key: OrderedDict[tuple[str, str, RelationshipType], GraphEdge] = OrderedDict()
        finding_node_lookup: dict[tuple[str, str], str] = {}
        valid_doc_ids: set[str] = set()
        valid_chunk_ids: set[str] = set()
        valid_pages: set[int] = set()

        for doc in documents:
            valid_doc_ids.add(doc.document_id)
            paper_label = (
                doc.research_topic
                if doc.research_topic and doc.research_topic.lower() != "unknown"
                else doc.document_id
            )
            paper_node_id = self._upsert_node(
                nodes_by_id,
                dedupe_index,
                prefix="paper",
                node_type=NodeType.RESEARCH_PAPER,
                label=paper_label,
                description=doc.research_problem,
                source_document_ids=[doc.document_id],
                explicit_id=f"paper:{doc.document_id}",
            )

            for concept in doc.concepts:
                doc_ids, c_chunks, c_pages = _extract_provenance(
                    concept.source_references, doc.document_id
                )
                valid_chunk_ids.update(c_chunks, concept.source_chunk_ids)
                valid_pages.update(c_pages)
                concept_node_id = self._upsert_node(
                    nodes_by_id,
                    dedupe_index,
                    prefix="concept",
                    node_type=NodeType.CONCEPT,
                    label=concept.name,
                    description=concept.description,
                    source_document_ids=doc_ids,
                )
                self._merge_or_add_edge(
                    edges_by_key,
                    source_node_id=paper_node_id,
                    target_node_id=concept_node_id,
                    relationship_type=RelationshipType.RELATED_TO,
                    evidence=concept.description,
                    source_document_ids=[doc.document_id],
                    source_chunk_ids=concept.source_chunk_ids or c_chunks,
                    page_references=c_pages,
                    confidence=1.0,
                )

            for method in doc.methodologies:
                doc_ids, m_chunks, m_pages = _extract_provenance(
                    method.source_references, doc.document_id
                )
                valid_chunk_ids.update(m_chunks)
                valid_pages.update(m_pages)
                method_node_id = self._upsert_node(
                    nodes_by_id,
                    dedupe_index,
                    prefix="method",
                    node_type=NodeType.METHODOLOGY,
                    label=method.name,
                    description=method.description,
                    source_document_ids=doc_ids,
                )
                self._merge_or_add_edge(
                    edges_by_key,
                    source_node_id=paper_node_id,
                    target_node_id=method_node_id,
                    relationship_type=RelationshipType.USES,
                    evidence=method.description,
                    source_document_ids=[doc.document_id],
                    source_chunk_ids=m_chunks,
                    page_references=m_pages,
                    confidence=1.0,
                )

            for finding in doc.findings:
                doc_ids, f_chunks, f_pages = _extract_provenance(
                    finding.source_references, doc.document_id
                )
                if finding.source_chunk_id:
                    f_chunks = list(dict.fromkeys([finding.source_chunk_id, *f_chunks]))
                if finding.page is not None and finding.page >= 0:
                    f_pages = list(dict.fromkeys([finding.page, *f_pages]))
                valid_chunk_ids.update(f_chunks)
                valid_pages.update(f_pages)

                finding_node_id = self._upsert_node(
                    nodes_by_id,
                    dedupe_index,
                    prefix="finding",
                    node_type=NodeType.FINDING,
                    label=finding.statement,
                    description=finding.evidence or finding.statement,
                    source_document_ids=doc_ids,
                    explicit_id=f"finding:{doc.document_id}:{finding.finding_id}",
                )
                finding_node_lookup[(doc.document_id, finding.finding_id)] = finding_node_id
                self._merge_or_add_edge(
                    edges_by_key,
                    source_node_id=finding_node_id,
                    target_node_id=paper_node_id,
                    relationship_type=RelationshipType.SUPPORTS,
                    evidence=finding.evidence or finding.statement,
                    source_document_ids=[doc.document_id],
                    source_chunk_ids=f_chunks,
                    page_references=f_pages,
                    confidence=1.0,
                )

            for limitation in doc.limitations:
                doc_ids, l_chunks, l_pages = _extract_provenance(
                    limitation.source_references, doc.document_id
                )
                valid_chunk_ids.update(l_chunks)
                valid_pages.update(l_pages)
                gap_node_id = self._upsert_node(
                    nodes_by_id,
                    dedupe_index,
                    prefix="gap",
                    node_type=NodeType.RESEARCH_GAP,
                    label=limitation.description,
                    description=limitation.impact or limitation.description,
                    source_document_ids=doc_ids,
                )
                self._merge_or_add_edge(
                    edges_by_key,
                    source_node_id=paper_node_id,
                    target_node_id=gap_node_id,
                    relationship_type=RelationshipType.RELATED_TO,
                    evidence=limitation.description,
                    source_document_ids=[doc.document_id],
                    source_chunk_ids=l_chunks,
                    page_references=l_pages,
                    confidence=1.0,
                )

        if synthesis is not None:
            for doc_id in synthesis.document_ids:
                valid_doc_ids.add(doc_id)

            for common in synthesis.common_findings:
                matched_nodes = [
                    finding_node_lookup[(ref.document_id, ref.finding_id)]
                    for ref in common.evidence_references
                    if ref.finding_id and (ref.document_id, ref.finding_id) in finding_node_lookup
                ]
                matched_nodes = list(dict.fromkeys(matched_nodes))
                if len(matched_nodes) >= 2:
                    doc_ids, chunk_ids, pages = _extract_evidence_refs_provenance(
                        common.evidence_references, common.supporting_document_ids
                    )
                    anchor = matched_nodes[0]
                    for other in matched_nodes[1:]:
                        self._merge_or_add_edge(
                            edges_by_key,
                            source_node_id=anchor,
                            target_node_id=other,
                            relationship_type=RelationshipType.SUPPORTS,
                            evidence=common.description,
                            source_document_ids=doc_ids,
                            source_chunk_ids=chunk_ids,
                            page_references=pages,
                            confidence=0.9,
                        )

            for contradiction in synthesis.contradictory_findings:
                side_a_nodes = list(
                    dict.fromkeys(
                        finding_node_lookup[(ref.document_id, ref.finding_id)]
                        for ref in contradiction.side_a_evidence_references
                        if ref.finding_id
                        and (ref.document_id, ref.finding_id) in finding_node_lookup
                    )
                )
                side_b_nodes = list(
                    dict.fromkeys(
                        finding_node_lookup[(ref.document_id, ref.finding_id)]
                        for ref in contradiction.side_b_evidence_references
                        if ref.finding_id
                        and (ref.document_id, ref.finding_id) in finding_node_lookup
                    )
                )
                if side_a_nodes and side_b_nodes:
                    doc_ids, chunk_ids, pages = _extract_evidence_refs_provenance(
                        contradiction.evidence_references, contradiction.supporting_document_ids
                    )
                    rel_type = (
                        RelationshipType.CONTRADICTS
                        if contradiction.is_genuine_contradiction
                        else RelationshipType.RELATED_TO
                    )
                    evidence_text = contradiction.description
                    if not contradiction.is_genuine_contradiction and contradiction.contextual_differences:
                        evidence_text = (
                            f"{contradiction.description} "
                            f"(Contextual difference: {contradiction.contextual_differences})"
                        )
                    for node_a in side_a_nodes:
                        for node_b in side_b_nodes:
                            if node_a != node_b:
                                self._merge_or_add_edge(
                                    edges_by_key,
                                    source_node_id=node_a,
                                    target_node_id=node_b,
                                    relationship_type=rel_type,
                                    evidence=evidence_text,
                                    source_document_ids=doc_ids,
                                    source_chunk_ids=chunk_ids,
                                    page_references=pages,
                                    confidence=0.95 if rel_type == RelationshipType.CONTRADICTS else 0.85,
                                )

            for gap in synthesis.recurring_limitations:
                doc_ids, chunk_ids, pages = _extract_evidence_refs_provenance(
                    gap.evidence_references, gap.supporting_document_ids
                )
                filtered_docs = [d for d in doc_ids if d in valid_doc_ids]
                if not filtered_docs:
                    continue
                gap_node_id = self._upsert_node(
                    nodes_by_id,
                    dedupe_index,
                    prefix="gap",
                    node_type=NodeType.RESEARCH_GAP,
                    label=gap.description,
                    description=gap.description,
                    source_document_ids=filtered_docs,
                )
                for doc_id in filtered_docs:
                    paper_node_id = f"paper:{doc_id}"
                    if paper_node_id in nodes_by_id:
                        self._merge_or_add_edge(
                            edges_by_key,
                            source_node_id=paper_node_id,
                            target_node_id=gap_node_id,
                            relationship_type=RelationshipType.RELATED_TO,
                            evidence=gap.description,
                            source_document_ids=[doc_id],
                            source_chunk_ids=chunk_ids,
                            page_references=pages,
                            confidence=0.9,
                        )

        return (
            nodes_by_id,
            edges_by_key,
            finding_node_lookup,
            valid_doc_ids,
            valid_chunk_ids,
            valid_pages,
        )

    def build_graph(
        self,
        extracted_documents: Sequence[ExtractedKnowledge],
        synthesis: Optional[ResearchSynthesis] = None,
    ) -> KnowledgeGraph:
        """Build and deterministically validate an evidence-backed KnowledgeGraph."""
        has_synthesis_docs = synthesis is not None and bool(synthesis.document_ids)
        if not extracted_documents and not has_synthesis_docs:
            return KnowledgeGraph(nodes=[], edges=[], warnings=[])

        (
            nodes_by_id,
            edges_by_key,
            _,
            valid_doc_ids,
            valid_chunk_ids,
            valid_pages,
        ) = self._build_deterministic_nodes_and_edges(extracted_documents, synthesis)

        warnings: list[str] = []
        if not nodes_by_id:
            return KnowledgeGraph(nodes=[], edges=[], warnings=[])

        prompt_content = format_graph_context(
            list(nodes_by_id.values()),
            extracted_documents,
            synthesis=synthesis,
        )

        try:
            raw_relationships = self._gemini.generate_json(
                prompt_content,
                _GraphRelationshipsResponse,
                system_prompt=GRAPH_RELATIONSHIP_SYSTEM_PROMPT,
                model=self.model,
            )
        except (GeminiServiceError, Exception) as exc:
            logger.warning(
                "Gemini graph relationship inference failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            warnings.append(
                f"Gemini relationship inference failed ({type(exc).__name__}); returning deterministic graph only: {exc}"
            )
            raw_relationships = _GraphRelationshipsResponse(relationships=[])

        for proposal in raw_relationships.relationships:
            src_id = proposal.source_node_id.strip()
            tgt_id = proposal.target_node_id.strip()
            if src_id not in nodes_by_id or tgt_id not in nodes_by_id:
                warnings.append(
                    f"Rejected edge ({src_id} -> {tgt_id}): one or both endpoint nodes do not exist."
                )
                continue
            if src_id == tgt_id:
                warnings.append(f"Rejected self-loop edge on '{src_id}'.")
                continue

            evidence = proposal.evidence.strip()
            if not evidence:
                warnings.append(
                    f"Rejected unsupported edge ({src_id} -[{proposal.relationship_type.value}]-> {tgt_id}): missing evidence."
                )
                continue

            grounded_docs = [
                d.strip()
                for d in proposal.source_document_ids
                if d and d.strip() in valid_doc_ids
            ]
            grounded_docs = list(dict.fromkeys(grounded_docs))
            if not grounded_docs:
                warnings.append(
                    f"Rejected unsupported edge ({src_id} -[{proposal.relationship_type.value}]-> {tgt_id}): no valid source_document_ids."
                )
                continue

            grounded_chunks = [
                c.strip()
                for c in proposal.source_chunk_ids
                if c and c.strip() in valid_chunk_ids
            ]
            grounded_pages = [p for p in proposal.page_references if p in valid_pages]

            self._merge_or_add_edge(
                edges_by_key,
                source_node_id=src_id,
                target_node_id=tgt_id,
                relationship_type=proposal.relationship_type,
                evidence=evidence,
                source_document_ids=grounded_docs,
                source_chunk_ids=grounded_chunks,
                page_references=grounded_pages,
                confidence=proposal.confidence,
            )

        final_edges = [
            edge.model_copy(update={"edge_id": f"edge-{idx}"})
            for idx, edge in enumerate(edges_by_key.values(), start=1)
        ]

        return KnowledgeGraph(
            nodes=list(nodes_by_id.values()),
            edges=final_edges,
            warnings=list(dict.fromkeys(warnings)),
        )
