"""Grounded context assembly combining semantic retrieval and graph context."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from knowledge.evidence.evidence_store import StoredEvidenceRecord
from rag.graph_retrieval import GraphContext
from rag.retrieval import RetrievalResult, RetrievedEvidenceChunk


class EvidenceSlot(BaseModel):
    """A citation-indexed evidence passage exposed to the answering component."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    marker: str
    evidence: Any
    score: float
    matched_via: str


class BuiltContext(BaseModel):
    """Grounded prompt context and verifiable evidence slot map."""

    prompt_context: str
    slots: dict[str, EvidenceSlot] = Field(default_factory=dict)
    has_evidence: bool = False


class ContextBuilder:
    """Assembles deduplicated, citation-indexed grounded context."""

    def __init__(self, max_chars: int = 12000) -> None:
        self._max_chars = max_chars

    def build(
        self,
        retrieval_result: RetrievalResult,
        graph_context: Optional[GraphContext] = None,
    ) -> BuiltContext:
        """Combine vector chunks, structured knowledge, and graph neighborhood into context."""
        merged_by_chunk: dict[str, RetrievedEvidenceChunk] = {}
        for item in retrieval_result.chunks:
            cid = item.evidence.chunk_id
            if cid not in merged_by_chunk or item.score > merged_by_chunk[cid].score:
                merged_by_chunk[cid] = item

        if graph_context is not None:
            for item in graph_context.evidence_chunks:
                cid = item.evidence.chunk_id
                if cid not in merged_by_chunk:
                    merged_by_chunk[cid] = item

        ordered_evidence = sorted(
            merged_by_chunk.values(),
            key=lambda r: (
                -r.score,
                r.evidence.document_id,
                r.evidence.page_number,
                r.evidence.chunk_id,
            ),
        )

        sections: list[str] = []
        slots: dict[str, EvidenceSlot] = {}
        total_chars = 0

        if retrieval_result.structured_knowledge:
            sk_lines = ["=== STRUCTURED KNOWLEDGE ==="]
            for sk in retrieval_result.structured_knowledge:
                sk_lines.append(f"- [{sk.entity_type}] {sk.name}: {sk.content}")
            sk_block = "\n".join(sk_lines)
            sections.append(sk_block)
            total_chars += len(sk_block)

        if graph_context and (graph_context.nodes or graph_context.edges):
            graph_lines = ["=== KNOWLEDGE GRAPH CONTEXT ==="]
            for node in graph_context.nodes:
                if node.node_type != "paper":
                    graph_lines.append(
                        f"- ({node.node_type}) {node.label}: {node.description}"
                    )
            for edge in graph_context.edges:
                graph_lines.append(
                    f"- ({edge.source_label}) --[{edge.relationship_type}]--> ({edge.target_label})"
                )
            graph_block = "\n".join(graph_lines)
            sections.append(graph_block)
            total_chars += len(graph_block)

        if ordered_evidence:
            ev_lines = ["=== ORIGINAL SOURCE EVIDENCE ==="]
            for idx, item in enumerate(ordered_evidence, start=1):
                marker = f"E{idx}"
                ev = item.evidence
                header = (
                    f"[{marker}] (file: {ev.file_name}, page: {ev.page_number}, "
                    f"section: {ev.section or 'N/A'}, document_id: {ev.document_id}, "
                    f"chunk_id: {ev.chunk_id})"
                )
                entry = f"{header}\n{ev.original_passage}"
                if total_chars + len(entry) > self._max_chars and slots:
                    break
                ev_lines.append(entry)
                total_chars += len(entry)
                slots[marker] = EvidenceSlot(
                    marker=marker,
                    evidence=ev,
                    score=item.score,
                    matched_via=item.matched_via,
                )
            sections.append("\n\n".join(ev_lines))

        return BuiltContext(
            prompt_context="\n\n".join(sections),
            slots=slots,
            has_evidence=len(slots) > 0,
        )

