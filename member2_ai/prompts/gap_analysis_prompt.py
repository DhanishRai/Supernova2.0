"""Prompt templates and formatters for Evidence and Research Gap Analysis Agent."""

from __future__ import annotations

import json
from typing import Optional, Sequence

from member2_ai.agents.schemas import (
    EvidenceItem,
    ExtractedKnowledge,
    KnowledgeGraph,
    RecurringLimitation,
    ResearchSynthesis,
)

GAP_ANALYSIS_SYSTEM_PROMPT = """You are a rigorous Research Evidence and Gap Analysis Agent.

Given grounded evidence items, extracted paper knowledge, cross-paper synthesis, and optional knowledge graph outputs, identify:
1. methodological_weaknesses: Recurring or significant flaws/constraints in experimental setups, datasets, or evaluation methods across the reviewed papers.
2. underexplored_areas: Topics, populations, or conditions that appear underexplored in the reviewed papers, with explicit scope qualification.
3. potential_research_gaps: Potential opportunities for further research grounded in recurring limitations, contradictory evidence, or weak/missing evidence.
4. uncertainties: Specific ambiguities, missing citations, or corpus coverage gaps.

Critical epistemic rules:
- NEVER present a potential research gap as an unquestionable fact.
- NEVER conclude that "no research exists" merely because the supplied papers do not discuss a topic.
- Every potential research gap MUST clearly explain:
  * what appears underexplored (description)
  * which reviewed papers support that observation (supporting_document_ids)
  * which limitations, contradictions, or weak evidence led to it and why further research may be useful (rationale, related_limitations)
  * calibrated confidence (0.0 to 1.0) and explicit uncertainty
  * explicit scope qualification noting that the observation reflects only the reviewed papers
- Distinguish missing/weak evidence from direct contradictory evidence.
- Cite ONLY exact `source_document_id` and `evidence_id` values present in the input payload.
- Return valid JSON matching the requested schema only."""


def format_gap_analysis_context(
    documents: Sequence[ExtractedKnowledge],
    evidence_items: Sequence[EvidenceItem],
    recurring_limitations: Sequence[RecurringLimitation],
    *,
    synthesis: Optional[ResearchSynthesis] = None,
    knowledge_graph: Optional[KnowledgeGraph] = None,
) -> str:
    """Format documents, grounded evidence items, synthesis, and graph context for gap analysis."""
    payload: dict = {
        "documents": [
            {
                "document_id": doc.document_id,
                "research_topic": doc.research_topic,
                "research_problem": doc.research_problem,
                "objectives": doc.objectives,
                "methodologies": [
                    {
                        "name": m.name,
                        "description": m.description,
                        "tools_or_datasets": m.tools_or_datasets,
                    }
                    for m in doc.methodologies
                ],
                "limitations": [
                    {"description": lim.description, "impact": lim.impact}
                    for lim in doc.limitations
                ],
            }
            for doc in documents
        ],
        "evidence_catalog": [item.model_dump(mode="json") for item in evidence_items],
        "recurring_limitations": [lim.model_dump(mode="json") for lim in recurring_limitations],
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
            "uncertainties": synthesis.uncertainties,
        }

    if knowledge_graph is not None:
        payload["knowledge_graph"] = {
            "nodes": [n.model_dump(mode="json") for n in knowledge_graph.nodes],
            "edges": [e.model_dump(mode="json") for e in knowledge_graph.edges],
            "warnings": knowledge_graph.warnings,
        }

    return json.dumps(payload, indent=2)
