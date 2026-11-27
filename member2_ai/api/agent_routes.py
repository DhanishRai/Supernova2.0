"""Member 2 agent routes to be included by the host FastAPI application."""

from __future__ import annotations

import logging
from typing import Sequence

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from member2_ai.agents.decision_agent import DecisionInput, DecisionReport, DecisionSupportAgent
from member2_ai.agents.gemini_service import GeminiServiceError
from member2_ai.agents.learning_agent import LearningPath, LearningPathInput, LearningAgent, Quiz, QuizInput
from member2_ai.agents.schemas import DocumentChunk, ExtractedKnowledge
from member2_ai.api.dependencies import (
    AgentRuntime,
    DocumentProvider,
    DocumentSetNotFoundError,
    get_agent_runtime,
    get_document_provider,
)
from member2_ai.api.schemas import (
    DecisionRequest,
    KnowledgeGraphSummary,
    LearningPathRequest,
    ProcessRequest,
    ProcessResponse,
    QuizRequest,
    ResearchInsightsResponse,
)
from member2_ai.orchestrator.state import WorkflowResult

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Member 2 research agents"])


def _missing_set() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "document_set_not_found", "message": "Document set was not found."})


def _missing_documents() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "documents_not_found", "message": "No matching documents were found in this document set."})


def _unexpected_error(operation: str, exc: Exception) -> HTTPException:
    logger.exception("Member 2 API operation failed: %s", operation)
    return HTTPException(status_code=500, detail={"code": "agent_processing_failed", "message": "Research agent processing failed."})


def _load_chunks(provider: DocumentProvider, document_set_id: str, document_ids: Sequence[str]):
    try:
        chunks = [
            chunk if isinstance(chunk, DocumentChunk) else DocumentChunk.model_validate(chunk)
            for chunk in provider.get_document_chunks(document_set_id, document_ids)
        ]
    except DocumentSetNotFoundError as exc:
        raise _missing_set() from exc
    except HTTPException:
        raise
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_document_data", "message": "Retrieved document chunks failed schema validation."}) from exc
    except Exception as exc:
        raise _unexpected_error("document chunk retrieval", exc) from exc
    if not chunks:
        raise _missing_documents()
    return chunks


def _load_knowledge(provider: DocumentProvider, document_set_id: str) -> list[ExtractedKnowledge]:
    try:
        documents = [
            document if isinstance(document, ExtractedKnowledge) else ExtractedKnowledge.model_validate(document)
            for document in provider.get_extracted_knowledge(document_set_id, None)
        ]
    except DocumentSetNotFoundError as exc:
        raise _missing_set() from exc
    except HTTPException:
        raise
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_document_data", "message": "Retrieved extracted knowledge failed schema validation."}) from exc
    except Exception as exc:
        raise _unexpected_error("extracted knowledge retrieval", exc) from exc
    if not documents:
        raise _missing_documents()
    return documents


def _workflow_response(result: WorkflowResult) -> ProcessResponse:
    uncertainties: list[str] = []
    if result.synthesis:
        uncertainties.extend(result.synthesis.uncertainties)
    if result.gap_analysis:
        uncertainties.extend(result.gap_analysis.uncertainties)
    if result.knowledge_graph:
        uncertainties.extend(result.knowledge_graph.warnings)
    return ProcessResponse(
        extracted_knowledge=result.extracted_knowledge,
        synthesis=result.synthesis,
        knowledge_graph=result.knowledge_graph,
        gap_analysis=result.gap_analysis,
        workflow_status=result.processing_status,
        errors=_safe_workflow_errors(result),
        uncertainties=list(dict.fromkeys(uncertainties)),
        node_statuses=result.node_statuses,
    )


def _safe_workflow_errors(result: WorkflowResult):
    return [
        error.model_copy(update={"message": "This workflow stage failed; see server logs for details."})
        for error in result.processing_errors
    ]


def _run_workflow(runtime: AgentRuntime, chunks) -> WorkflowResult:
    try:
        return runtime.workflow.run(chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_workflow_request", "message": "The supplied document input is invalid."}) from exc
    except GeminiServiceError as exc:
        raise _unexpected_error("research workflow", exc) from exc
    except Exception as exc:
        raise _unexpected_error("research workflow", exc) from exc


@router.post("/api/agents/process", response_model=ProcessResponse)
def process_documents(
    payload: ProcessRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ProcessResponse:
    """Run extraction, synthesis, graph construction, and gap analysis."""
    chunks = _load_chunks(provider, payload.document_set_id, payload.document_ids)
    return _workflow_response(_run_workflow(runtime, chunks))


@router.get("/api/research/insights/{document_set_id}", response_model=ResearchInsightsResponse)
def research_insights(
    document_set_id: str,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ResearchInsightsResponse:
    """Calculate insights from the document set's available source chunks."""
    chunks = _load_chunks(provider, document_set_id, [])
    result = _run_workflow(runtime, chunks)
    synthesis = result.synthesis
    gap = result.gap_analysis
    graph = result.knowledge_graph
    evidence = ([*(gap.supporting_evidence if gap else []), *(gap.contradictory_evidence if gap else [])])
    uncertainties: list[str] = []
    if synthesis:
        uncertainties.extend(synthesis.uncertainties)
    if gap:
        uncertainties.extend(gap.uncertainties)
    if graph:
        uncertainties.extend(graph.warnings)
    return ResearchInsightsResponse(
        document_set_id=document_set_id,
        common_topics=synthesis.common_topics if synthesis else [],
        research_trends=synthesis.research_trends if synthesis else [],
        contradictory_findings=synthesis.contradictory_findings if synthesis else [],
        research_gaps=gap.potential_research_gaps if gap else [],
        knowledge_graph_summary=KnowledgeGraphSummary(
            node_count=len(graph.nodes) if graph else 0,
            edge_count=len(graph.edges) if graph else 0,
            node_labels=[node.label for node in graph.nodes] if graph else [],
            warnings=graph.warnings if graph else [],
        ),
        evidence_assessments=evidence,
        workflow_status=result.processing_status,
        errors=_safe_workflow_errors(result),
        uncertainties=list(dict.fromkeys(uncertainties)),
        keyInsights=[t.topic if hasattr(t, 'topic') else str(t) for t in (synthesis.common_topics if synthesis else [])],
        contradictions=synthesis.contradictory_findings if synthesis else [],
        trends=[t.trend if hasattr(t, 'trend') else str(t) for t in (synthesis.research_trends if synthesis else [])],
    )


@router.get("/api/research/insights", response_model=ResearchInsightsResponse)
def research_insights_query(
    document_set_id: str = "default-set",
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ResearchInsightsResponse:
    return research_insights(document_set_id=document_set_id, provider=provider, runtime=runtime)


@router.get("/api/learning/path", response_model=LearningPath)
def get_learning_path_query(
    document_set_id: str = "default-set",
    learning_goal: str = "Comprehensive understanding",
    user_level: str = "intermediate",
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
):
    from member2_ai.agents.learning_agent import UserLevel
    try:
        lvl = UserLevel[user_level.upper()]
    except Exception:
        lvl = UserLevel.INTERMEDIATE
    payload = LearningPathRequest(
        document_set_id=document_set_id,
        learning_goal=learning_goal,
        user_level=lvl,
    )
    return learning_path(payload=payload, provider=provider, runtime=runtime)


@router.get("/api/learning/quiz", response_model=Quiz)
def get_learning_quiz_query(
    document_set_id: str = "default-set",
    topic: str = "Core Concepts",
    difficulty: str = "intermediate",
    question_count: int = 5,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
):
    from member2_ai.agents.learning_agent import QuizDifficulty
    try:
        diff = QuizDifficulty[difficulty.upper()]
    except Exception:
        diff = QuizDifficulty.INTERMEDIATE
    payload = QuizRequest(
        document_set_id=document_set_id,
        topic=topic,
        difficulty=diff,
        question_count=question_count,
    )
    return learning_quiz(payload=payload, provider=provider, runtime=runtime)


@router.post("/api/learning/path", response_model=LearningPath)
def learning_path(
    payload: LearningPathRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
):
    documents = _load_knowledge(provider, payload.document_set_id)
    try:
        return runtime.learning_agent.generate_learning_path(
            documents,
            LearningPathInput(
                document_set_id=payload.document_set_id,
                document_ids=[doc.document_id for doc in documents],
                learning_goal=payload.learning_goal,
                user_level=payload.user_level,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_learning_request", "message": "The learning request could not be processed."}) from exc
    except GeminiServiceError as exc:
        raise _unexpected_error("learning path", exc) from exc
    except Exception as exc:
        raise _unexpected_error("learning path", exc) from exc


@router.post("/api/learning/quiz", response_model=Quiz)
def learning_quiz(
    payload: QuizRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
):
    documents = _load_knowledge(provider, payload.document_set_id)
    try:
        return runtime.learning_agent.generate_quiz(
            documents,
            QuizInput(
                document_set_id=payload.document_set_id,
                document_ids=[doc.document_id for doc in documents],
                topic=payload.topic,
                difficulty=payload.difficulty,
                question_count=payload.question_count,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_quiz_request", "message": "The quiz request could not be processed."}) from exc
    except GeminiServiceError as exc:
        raise _unexpected_error("quiz generation", exc) from exc
    except Exception as exc:
        raise _unexpected_error("quiz generation", exc) from exc


@router.post("/api/decision/analyze", response_model=DecisionReport)
def decision_analysis(
    payload: DecisionRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
):
    documents = _load_knowledge(provider, payload.document_set_id)
    try:
        return runtime.decision_agent.generate_decision_report(
            documents,
            DecisionInput(
                decision_question=payload.research_question,
                candidate_approaches=payload.candidate_approaches,
                context=payload.context,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_decision_request", "message": "The decision request could not be processed."}) from exc
    except GeminiServiceError as exc:
        raise _unexpected_error("decision analysis", exc) from exc
    except Exception as exc:
        raise _unexpected_error("decision analysis", exc) from exc
