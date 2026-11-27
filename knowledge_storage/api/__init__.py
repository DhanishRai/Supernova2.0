"""FastAPI integration package for Member 3 Knowledge & RAG."""

try:
    from .routes import (
        KnowledgeRAGService,
        build_service_from_env,
        create_app,
        register_routes,
        router,
    )
except ImportError:
    from api.routes import (
        KnowledgeRAGService,
        build_service_from_env,
        create_app,
        register_routes,
        router,
    )

__all__ = [
    "KnowledgeRAGService",
    "build_service_from_env",
    "create_app",
    "register_routes",
    "router",
]
