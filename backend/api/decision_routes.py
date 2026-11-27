"""Decision support and hypothesis evaluation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from agents.decision_agent import DecisionReport
from backend.api.agent_routes import decision_analysis
from backend.api.agent_dependencies import AgentRuntime, DocumentProvider, get_agent_runtime, get_document_provider
from backend.api.agent_schemas import DecisionRequest

router = APIRouter(prefix="/api/decision", tags=["decision"])

@router.post("/analyze", response_model=DecisionReport)
def analyze_decision(
    payload: DecisionRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> DecisionReport:
    """Evaluate candidate approaches against empirical research evidence."""
    return decision_analysis(payload=payload, provider=provider, runtime=runtime)

__all__ = ["router"]
