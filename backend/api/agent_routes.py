"""AI Agent processing routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from member2_ai.api.agent_routes import process_documents
from member2_ai.api.dependencies import (
    AgentRuntime,
    DocumentProvider,
    get_agent_runtime,
    get_document_provider,
)
from member2_ai.api.schemas import ProcessRequest, ProcessResponse

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.post("/process", response_model=ProcessResponse)
def process_agent_documents(
    payload: ProcessRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ProcessResponse:
    """Run extraction, synthesis, graph construction, and gap analysis across documents."""
    return process_documents(payload=payload, provider=provider, runtime=runtime)


__all__ = ["router"]
