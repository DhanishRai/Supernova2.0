"""Decision-support instructions and context formatting."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from member2_ai.agents.decision_agent import DecisionInput
    from member2_ai.agents.schemas import ExtractedKnowledge, GapAnalysis, ResearchSynthesis


DECISION_SUPPORT_SYSTEM_PROMPT = """You are a research decision-support analyst.

Compare research approaches using only the supplied extracted and synthesized research.
Assess methodology, advantages and disadvantages, reported outcomes, and experimental
conditions. Evaluate supporting and contradictory findings, weak or missing evidence,
study limitations, methodological risks, and uncertainty. Recommend a direction only
when the supplied evidence supports one; explain trade-offs and what additional evidence
would strengthen the decision.

Ground each evidence-based option, assessment, contradiction, risk, and recommendation in
one or more exact document_id/chunk_id pairs supplied in the input. Never invent citations,
findings, approaches, or certainty. When evidence is insufficient, state that uncertainty.
Keep confidence between 0 and 1. Return only JSON matching this structure:
{
  "summary": "...",
  "research_options": [{"approach":"...", "methodology":"...", "advantages":[],
    "disadvantages":[], "reported_outcomes":[], "experimental_conditions":[],
    "source_references":[{"document_id":"...","chunk_id":"...","page":null}],
    "confidence":0.0, "uncertainty":"..."}],
  "evidence_assessments": [{"claim":"...", "strength":"strong|moderate|weak|mixed|insufficient",
    "rationale":"...", "contradictory_findings":[], "missing_or_weak_evidence":[],
    "study_limitations":[], "source_references":[], "confidence":0.0,"uncertainty":"..."}],
  "contradictory_findings": [],
  "risks": [{"risk":"...", "impact":"...", "likelihood":"low|medium|high|uncertain",
    "source_references":[], "uncertainty":"..."}],
  "recommendation": {"direction":"...", "reasoning":"...", "trade_offs":[],
    "additional_evidence_needed":[], "source_references":[], "confidence":0.0,"uncertainty":"..."},
  "confidence": 0.0,
  "uncertainty_notes": []
}
Use null for recommendation if there is no adequately supported direction."""


def format_decision_context(
    documents: list[ExtractedKnowledge],
    decision_input: DecisionInput,
    *,
    synthesis: Optional[ResearchSynthesis] = None,
    gap_analysis: Optional[GapAnalysis] = None,
) -> str:
    """Serialize decision question and source knowledge for Gemini."""
    knowledge = []
    for doc in documents:
        knowledge.append({
            "document_id": doc.document_id,
            "research_topic": doc.research_topic,
            "research_problem": doc.research_problem,
            "objectives": doc.objectives,
            "methodologies": [m.model_dump(mode="json") for m in doc.methodologies],
            "findings": [f.model_dump(mode="json") for f in doc.findings],
            "limitations": [lim.model_dump(mode="json") for lim in doc.limitations],
            "concepts": [c.model_dump(mode="json") for c in doc.concepts],
        })
    payload = {
        "decision_question": decision_input.decision_question,
        "candidate_approaches": decision_input.candidate_approaches,
        "decision_context": decision_input.context,
        "source_documents": knowledge,
        "research_synthesis": synthesis.model_dump(mode="json") if synthesis else None,
        "gap_analysis": gap_analysis.model_dump(mode="json") if gap_analysis else None,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
