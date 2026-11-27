"""Prompt templates and formatters for the Cross-Paper Synthesis Agent."""

from __future__ import annotations

import json
from typing import Sequence

from member2_ai.agents.schemas import ExtractedKnowledge

SYNTHESIS_SYSTEM_PROMPT = """You are a rigorous Cross-Paper Research Synthesis Agent.

Your task is to compare extracted structured knowledge across multiple research documents and produce an evidence-backed synthesis.

Analyze and report:
1. common_topics: Shared research topics across >= 2 documents.
2. common_findings: Findings supported by >= 2 distinct documents (NEVER claim agreement from a single document).
3. contradictory_findings: Conflicting or diverging claims across distinct documents, with explicit side_a and side_b evidence references.
   - Distinguish genuine contradictions (is_genuine_contradiction=true) from discrepancies caused by differences in datasets, populations, experimental conditions, or methodologies (is_genuine_contradiction=false, explained in contextual_differences).
4. methodology_comparisons: Repeated methodologies and differences between research approaches, datasets, or experimental conditions.
5. recurring_limitations: Limitations appearing across >= 2 documents.
6. research_trends: Overarching themes or trajectories across the supplied papers.
7. uncertainties: Ambiguities, missing evidence, or cases where differences cannot be resolved from the supplied papers.

Strict grounding rules:
- NEVER invent findings, document_ids, finding_ids, chunk_ids, or page numbers.
- Cite ONLY (document_id, finding_id) pairs and document_ids explicitly present in the input payload.
- Include supporting_document_ids and finding_refs ({document_id, finding_id}) for every comparison item when available.
- For contradictions, provide evidence from both side_a and side_b whenever available.
- Return valid JSON matching the requested schema only."""

HIERARCHICAL_MERGE_SYSTEM_PROMPT = """You are a Senior Meta-Synthesis Agent merging intermediate cross-paper synthesis batches into one unified synthesis.

Rules:
- Preserve and combine common_topics, common_findings, contradictory_findings, methodology_comparisons, recurring_limitations, research_trends, and uncertainties across all batches.
- Also compare the per-document summaries so findings/topics/limitations appearing in different batches are unified when they align or conflict.
- NEVER claim agreement (common_findings, common_topics, recurring_limitations) unless >= 2 distinct documents support it.
- NEVER invent document_ids or finding_ids; use ONLY identifiers present in the input.
- Preserve both side_a and side_b evidence references on every contradiction, distinguishing genuine contradictions from dataset/population/methodology differences.
- Return valid JSON matching the requested schema only."""


def format_documents_for_synthesis(documents: Sequence[ExtractedKnowledge]) -> str:
    """Serialize ExtractedKnowledge objects into a compact, grounded prompt payload."""
    if not documents:
        raise ValueError("documents must not be empty when formatting synthesis input.")

    payload = []
    for doc in documents:
        payload.append(
            {
                "document_id": doc.document_id,
                "research_topic": doc.research_topic,
                "research_problem": doc.research_problem,
                "objectives": doc.objectives,
                "concepts": [
                    {
                        "concept_id": c.concept_id,
                        "name": c.name,
                        "description": c.description,
                        "source_chunk_ids": c.source_chunk_ids,
                    }
                    for c in doc.concepts
                ],
                "methodologies": [
                    {
                        "name": m.name,
                        "description": m.description,
                        "tools_or_datasets": m.tools_or_datasets,
                    }
                    for m in doc.methodologies
                ],
                "findings": [
                    {
                        "finding_id": f.finding_id,
                        "statement": f.statement,
                        "evidence": f.evidence,
                        "source_document_id": f.source_document_id or doc.document_id,
                        "source_chunk_id": f.source_chunk_id or None,
                        "page": f.page,
                    }
                    for f in doc.findings
                ],
                "limitations": [
                    {
                        "description": lim.description,
                        "impact": lim.impact,
                    }
                    for lim in doc.limitations
                ],
            }
        )
    return json.dumps({"documents": payload}, indent=2)


def format_hierarchical_merge_input(
    batch_summaries: Sequence[dict],
    documents: Sequence[ExtractedKnowledge],
) -> str:
    """Serialize intermediate batch syntheses alongside compact document finding indexes."""
    doc_index = [
        {
            "document_id": doc.document_id,
            "research_topic": doc.research_topic,
            "research_problem": doc.research_problem,
            "methodologies": [m.name for m in doc.methodologies],
            "findings": [
                {
                    "finding_id": f.finding_id,
                    "statement": f.statement,
                    "evidence": f.evidence,
                }
                for f in doc.findings
            ],
            "limitations": [lim.description for lim in doc.limitations],
        }
        for doc in documents
    ]
    return json.dumps(
        {
            "batch_syntheses": list(batch_summaries),
            "document_index": doc_index,
        },
        indent=2,
    )
