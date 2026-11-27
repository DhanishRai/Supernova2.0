"""Integration contracts and request-scoped access to Member 2 services."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, Sequence

from fastapi import HTTPException, Request

from agents.decision_agent import DecisionSupportAgent
from agents.gemini_service import GeminiService
from agents.learning_agent import LearningAgent
from agents.schemas import DocumentChunk, ExtractedKnowledge
from backend.orchestrator.workflow import ResearchWorkflow

logger = logging.getLogger(__name__)


class DocumentSetNotFoundError(Exception):
    """Raised by the host application's provider when a document set is absent."""


class DocumentProvider(Protocol):
    """Required adapter to Member 1's document storage/retrieval interface.

    Implementations should scope both lookups by document_set_id, verify requested
    IDs belong to that set, and return Member 2's canonical model objects. No storage
    technology or collection layout is prescribed by this contract.
    """

    def get_document_chunks(
        self, document_set_id: str, document_ids: Sequence[str]
    ) -> Sequence[DocumentChunk]: ...

    def get_extracted_knowledge(
        self, document_set_id: str, document_ids: Sequence[str] | None = None
    ) -> Sequence[ExtractedKnowledge]: ...


@dataclass
class AgentRuntime:
    """Reusable Member 2 agent instances, optionally supplied by the host app."""

    workflow: ResearchWorkflow
    learning_agent: LearningAgent
    decision_agent: DecisionSupportAgent


def get_document_provider(request: Request) -> DocumentProvider:
    """Resolve the host-provided document adapter from ``app.state``."""
    provider = getattr(request.app.state, "member2_document_provider", None)
    if provider is None:
        raise HTTPException(
            status_code=500,
            detail={
                "code": "document_provider_not_configured",
                "message": "The host application has not configured Member 2 document retrieval.",
            },
        )
    return provider


def get_agent_runtime(request: Request) -> AgentRuntime:
    """Reuse host-configured agents or lazily build them around one Gemini service."""
    runtime = getattr(request.app.state, "member2_agent_runtime", None)
    if runtime is not None:
        return runtime
    try:
        # The workflow creates its own Gemini client inside a supervised child
        # process. Learning and decision requests continue to use this API worker's
        # service instance.
        service = GeminiService()
        import os
        process_isolated = (
            os.getenv("WORKFLOW_PROCESS_ISOLATED", "false").strip().lower() in {"1", "true", "yes"}
            if os.name == "nt"
            else True
        )
        runtime = AgentRuntime(
            workflow=ResearchWorkflow(gemini_service=service, process_isolated=process_isolated),
            learning_agent=LearningAgent(service),
            decision_agent=DecisionSupportAgent(service),
        )
    except Exception as exc:  # config issues should not leak their internals to clients
        logger.exception("Unable to initialize Member 2 agent runtime")
        raise HTTPException(
            status_code=500,
            detail={"code": "agent_runtime_unavailable", "message": "Research agents are unavailable."},
        ) from exc
    request.app.state.member2_agent_runtime = runtime
    return runtime
