"""Research synthesis and cross-paper insights routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from backend.api.agent_routes import research_insights, research_insights_query
from backend.api.agent_dependencies import AgentRuntime, DocumentProvider, get_agent_runtime, get_document_provider
from backend.api.agent_schemas import ResearchInsightsResponse

router = APIRouter(prefix="/api/research", tags=["research"])

@router.get("/insights/{document_set_id}", response_model=ResearchInsightsResponse)
def get_insights_by_id(
    document_set_id: str,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ResearchInsightsResponse:
    """Retrieve cross-paper synthesis and gap insights for a document set."""
    return research_insights(document_set_id=document_set_id, provider=provider, runtime=runtime)

@router.get("/insights", response_model=ResearchInsightsResponse)
def get_insights_query(
    document_set_id: str = "default-set",
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ResearchInsightsResponse:
    """Retrieve cross-paper synthesis and gap insights via query parameter."""
    return research_insights_query(document_set_id=document_set_id, provider=provider, runtime=runtime)

__all__ = ["router"]
