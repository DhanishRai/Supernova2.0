"""Prompt templates and formatters for the Evidence-Backed Knowledge Graph Agent."""

from __future__ import annotations

import json
from typing import Optional, Sequence

from member2_ai.agents.schemas import ExtractedKnowledge, GraphNode, ResearchSynthesis

GRAPH_RELATIONSHIP_SYSTEM_PROMPT = """You are an Evidence-Backed Knowledge Graph Construction Agent.

Given a fixed catalog of validated graph nodes and source document/synthesis evidence, infer ONLY well-supported directed relationships between existing nodes.

Allowed relationship_type values:
- IS_A: Taxonomy or specialization relationship (e.g., Concept A IS_A Concept B).
- USES: A methodology or paper uses a concept, technique, or dataset/methodology.
- DEPENDS_ON: A concept, finding, or methodology conceptually or operationally depends on another.
- SUPPORTS: A finding or paper provides empirical or theoretical support for a concept, finding, or paper.
- CONTRADICTS: A finding directly contradicts another finding or claim.
- RELATED_TO: Strong documented topical or gap relationship when none of the more specific types fit.

Strict grounding rules:
- Use ONLY exact node_id values present in the supplied node catalog for source_node_id and target_node_id.
- NEVER create self-loops (source_node_id == target_node_id).
- NEVER invent nodes, document IDs, chunk IDs, page numbers, or unsupported relationships.
- Every proposed relationship MUST include concrete non-empty `evidence` text grounded in the input, plus valid `source_document_ids` (and `source_chunk_ids` / `page_references` when present in the input).
- Confidence must be a float between 0.0 and 1.0 reflecting strength of explicit evidence.
- Return valid JSON matching the requested schema only."""


def format_graph_context(
    nodes: Sequence[GraphNode],
    documents: Sequence[ExtractedKnowledge],
    synthesis: Optional[ResearchSynthesis] = None,
) -> str:
    """Serialize node catalog, extracted document context, and optional synthesis for relationship inference."""
    node_catalog = [
        {
            "node_id": n.node_id,
            "node_type": n.node_type.value,
            "label": n.label,
            "description": n.description,
            "source_document_ids": n.source_document_ids,
        }
        for n in nodes
    ]

    doc_context = [
        {
            "document_id": doc.document_id,
            "research_topic": doc.research_topic,
            "research_problem": doc.research_problem,
            "concepts": [
                {
                    "name": c.name,
                    "description": c.description,
                    "source_chunk_ids": c.source_chunk_ids,
                    "pages": [r.page for r in c.source_references if r.page is not None],
                }
                for c in doc.concepts
            ],
            "methodologies": [
                {
                    "name": m.name,
                    "description": m.description,
                    "source_chunk_ids": [r.chunk_id for r in m.source_references],
                    "pages": [r.page for r in m.source_references if r.page is not None],
                }
                for m in doc.methodologies
            ],
            "findings": [
                {
                    "finding_id": f.finding_id,
                    "statement": f.statement,
                    "evidence": f.evidence,
                    "source_chunk_id": f.source_chunk_id or None,
                    "page": f.page,
                }
                for f in doc.findings
            ],
            "limitations": [
                {
                    "description": lim.description,
                    "source_chunk_ids": [r.chunk_id for r in lim.source_references],
                    "pages": [r.page for r in lim.source_references if r.page is not None],
                }
                for lim in doc.limitations
            ],
        }
        for doc in documents
    ]

    payload: dict = {
        "nodes": node_catalog,
        "documents": doc_context,
    }
    if synthesis is not None:
        payload["synthesis"] = {
            "common_topics": [t.model_dump(mode="json") for t in synthesis.common_topics],
            "common_findings": [f.model_dump(mode="json") for f in synthesis.common_findings],
            "contradictory_findings": [
                c.model_dump(mode="json") for c in synthesis.contradictory_findings
            ],
            "methodology_comparisons": [
                m.model_dump(mode="json") for m in synthesis.methodology_comparisons
            ],
            "recurring_limitations": [
                lim.model_dump(mode="json") for lim in synthesis.recurring_limitations
            ],
        }

    return json.dumps(payload, indent=2)
