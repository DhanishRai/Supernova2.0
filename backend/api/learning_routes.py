"""Adaptive learning and recall quiz routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from member2_ai.agents.learning_agent import LearningPath, Quiz
from member2_ai.api.agent_routes import (
    get_learning_path_query,
    get_learning_quiz_query,
    learning_path,
    learning_quiz,
)
from member2_ai.api.dependencies import AgentRuntime, DocumentProvider, get_agent_runtime, get_document_provider
from member2_ai.api.schemas import LearningPathRequest, QuizRequest

router = APIRouter(prefix="/api/learning", tags=["learning"])

@router.post("/path", response_model=LearningPath)
def create_learning_path(
    payload: LearningPathRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> LearningPath:
    """Generate a personalized learning path from internalized research."""
    return learning_path(payload=payload, provider=provider, runtime=runtime)

@router.get("/path", response_model=LearningPath)
def get_learning_path(
    document_set_id: str = "default-set",
    learning_goal: str = "Comprehensive understanding",
    user_level: str = "intermediate",
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> LearningPath:
    """Fetch structured learning path via query parameters."""
    return get_learning_path_query(
        document_set_id=document_set_id,
        learning_goal=learning_goal,
        user_level=user_level,
        provider=provider,
        runtime=runtime,
    )

@router.post("/quiz", response_model=Quiz)
def create_quiz(
    payload: QuizRequest,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> Quiz:
    """Generate multiple-choice recall quiz questions."""
    return learning_quiz(payload=payload, provider=provider, runtime=runtime)

@router.get("/quiz", response_model=Quiz)
def get_quiz(
    document_set_id: str = "default-set",
    topic: str = "Core Concepts",
    difficulty: str = "intermediate",
    question_count: int = 5,
    provider: DocumentProvider = Depends(get_document_provider),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> Quiz:
    """Fetch quiz questions via query parameters."""
    return get_learning_quiz_query(
        document_set_id=document_set_id,
        topic=topic,
        difficulty=difficulty,
        question_count=question_count,
        provider=provider,
        runtime=runtime,
    )

__all__ = ["router"]
