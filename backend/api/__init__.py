"""API routes package for Rapid Knowledge Internalization."""

from backend.api.agent_routes import router as agent_router
from backend.api.decision_routes import router as decision_router
from backend.api.document_routes import router as document_router
from backend.api.knowledge_routes import router as knowledge_router
from backend.api.learning_routes import router as learning_router
from backend.api.research_routes import router as research_router

__all__ = [
    "agent_router",
    "decision_router",
    "document_router",
    "knowledge_router",
    "learning_router",
    "research_router",
]
