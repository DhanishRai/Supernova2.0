"""Coordinated FastAPI routes and service orchestration for Member 3 Knowledge & RAG."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from pymongo.database import Database

try:
    from backend.api.knowledge_schemas import (
        DocumentDetailsResponse,
        GraphUpdateRequest,
        GraphUpdateResponse,
        KnowledgeQueryRequest,
        KnowledgeQueryResponse,
        KnowledgeRetrieveRequest,
        KnowledgeRetrieveResponse,
        ReactFlowGraphResponse,
        StoreKnowledgeRequest,
        StoreKnowledgeResponse,
    )
except ImportError:
    from backend.api.knowledge_schemas import (
        DocumentDetailsResponse,
        GraphUpdateRequest,
        GraphUpdateResponse,
        KnowledgeQueryRequest,
        KnowledgeQueryResponse,
        KnowledgeRetrieveRequest,
        KnowledgeRetrieveResponse,
        ReactFlowGraphResponse,
        StoreKnowledgeRequest,
        StoreKnowledgeResponse,
    )
from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_builder import KnowledgeGraphBuilder
from knowledge.graph.graph_exporter import GraphExporter
from knowledge.graph.graph_store import GraphStore
from knowledge.mongo.models import (
    DocumentMetadataRecord,
    KnowledgeBundleRecord,
    ProcessingStatus,
    ProcessingStatusRecord,
)
from knowledge.mongo.repositories import (
    DocumentRepository,
    GraphSnapshotRepository,
    KnowledgeBundleRepository,
    ProcessingStatusRepository,
    get_mongo_database,
)
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import UnifiedKnowledgeBundle
from knowledge.okf.validator import OKFValidator
from knowledge.qdrant import VectorStoreProtocol, get_vector_store
from rag.citation_builder import CitationBuilder, GroundedAnswerGenerator
from rag.context_builder import ContextBuilder
from rag.embeddings import Embedder, embed_knowledge_bundle, get_embedder
from rag.graph_retrieval import GraphRetriever
from rag.retrieval import SemanticRetriever

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class KnowledgeRAGService:
    """Orchestrates OKF, EvidenceStore, Qdrant, NetworkX, MongoDB, and Grounded RAG."""

    def __init__(
        self,
        vector_store: VectorStoreProtocol,
        evidence_store: EvidenceStore,
        graph_store: GraphStore,
        mongo_db: Any,
        embedder: Embedder,
        answer_generator: Optional[GroundedAnswerGenerator] = None,
    ) -> None:
        self.vector_store = vector_store
        self.evidence_store = evidence_store
        self.graph_store = graph_store
        self.embedder = embedder

        self.knowledge_builder = KnowledgeBuilder()
        self.validator = OKFValidator()
        self.graph_builder = KnowledgeGraphBuilder()
        self.graph_exporter = GraphExporter()

        self.doc_repo = DocumentRepository(mongo_db)
        self.bundle_repo = KnowledgeBundleRepository(mongo_db)
        self.status_repo = ProcessingStatusRepository(mongo_db)
        self.snapshot_repo = GraphSnapshotRepository(mongo_db)
        if self.graph_store._snapshot_repo is None:
            self.graph_store._snapshot_repo = self.snapshot_repo

        self.semantic_retriever = SemanticRetriever(embedder, vector_store, evidence_store)
        self.graph_retriever = GraphRetriever(graph_store, evidence_store)
        self.context_builder = ContextBuilder()
        self.citation_builder = CitationBuilder(evidence_store)
        self.answer_generator = answer_generator or GroundedAnswerGenerator()

    def store(self, request: StoreKnowledgeRequest) -> StoreKnowledgeResponse:
        """Build/validate OKF bundle, store evidence, embed to Qdrant, update graph & Mongo."""
        bundle = self._resolve_bundle(
            bundle=request.bundle,
            document_set_id=request.document_set_id,
            documents=request.documents,
            extractions=request.extractions,
        )
        validation = self.validator.validate(bundle, strict_evidence=request.strict_evidence)
        if not validation.is_valid:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"message": "OKF bundle validation failed", "errors": validation.errors},
            )

        doc_set_id = bundle.document_set_id
        self.status_repo.upsert(
            ProcessingStatusRecord(
                job_id=f"store_{doc_set_id}",
                document_set_id=doc_set_id,
                stage="knowledge_store",
                status=ProcessingStatus.PROCESSING,
            )
        )

        # 1. Preserve original evidence
        evidence_stored = self.evidence_store.ingest_bundle(bundle)

        # 2. Generate embeddings & upsert to Qdrant (deterministic IDs prevent duplicates)
        chunks, chunk_vecs, entities, entity_vecs = embed_knowledge_bundle(self.embedder, bundle)
        chunks_indexed = self.vector_store.upsert_chunks(chunks, chunk_vecs)
        entities_indexed = self.vector_store.upsert_structured_knowledge(
            entities, entity_vecs, document_set_id=doc_set_id
        )

        # 3. Build/update NetworkX graph and persist snapshot
        existing_graph = self.graph_store.load(doc_set_id)
        updated_graph = self.graph_builder.build_from_bundle(bundle, existing_graph=existing_graph)
        snapshot = self.graph_store.save(doc_set_id, updated_graph)

        # 4. Persist metadata to MongoDB
        for doc in bundle.documents:
            self.doc_repo.upsert(
                DocumentMetadataRecord.from_document(doc, status=ProcessingStatus.COMPLETED)
            )
        self.bundle_repo.upsert(
            KnowledgeBundleRecord.from_bundle(bundle, status=ProcessingStatus.COMPLETED)
        )
        self.status_repo.upsert(
            ProcessingStatusRecord(
                job_id=f"store_{doc_set_id}",
                document_set_id=doc_set_id,
                stage="knowledge_store",
                status=ProcessingStatus.COMPLETED,
                details={
                    "chunks_indexed": chunks_indexed,
                    "entities_indexed": entities_indexed,
                    "graph_nodes": updated_graph.number_of_nodes(),
                },
            )
        )

        return StoreKnowledgeResponse(
            document_set_id=doc_set_id,
            document_ids=[d.document_id for d in bundle.documents],
            validation=validation,
            chunks_indexed=chunks_indexed,
            entities_indexed=entities_indexed,
            evidence_records_stored=evidence_stored,
            graph_nodes=updated_graph.number_of_nodes(),
            graph_edges=updated_graph.number_of_edges(),
            snapshot=snapshot,
        )

    def retrieve(self, request: KnowledgeRetrieveRequest) -> KnowledgeRetrieveResponse:
        """Hybrid semantic + graph retrieval reusable by downstream agents."""
        retrieval_res = self.semantic_retriever.retrieve(
            question=request.question,
            document_set_id=request.document_set_id,
            document_id=request.document_id,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )

        graph_context = None
        if request.include_graph and request.document_set_id:
            graph_context = self.graph_retriever.retrieve(
                question=request.question,
                document_set_id=request.document_set_id,
                seed_entity_ids=retrieval_res.seed_entity_ids,
                hops=request.graph_hops,
            )

        built_context = self.context_builder.build(
            retrieval_result=retrieval_res,
            graph_context=graph_context,
        )
        citation_res = self.citation_builder.build_citations(
            answer_text="",
            built_context=built_context,
            include_all_slots_if_unmarked=True,
        )

        return KnowledgeRetrieveResponse(
            question=request.question,
            document_set_id=request.document_set_id,
            has_evidence=built_context.has_evidence,
            grounded_context=built_context.prompt_context,
            retrieved_chunks=retrieval_res.chunks,
            structured_knowledge=retrieval_res.structured_knowledge,
            graph_context=graph_context,
            citations=citation_res.citations,
        )

    def query(self, request: KnowledgeQueryRequest) -> KnowledgeQueryResponse:
        """Execute full grounded RAG workflow with strict citation verification."""
        retrieval_res = self.semantic_retriever.retrieve(
            question=request.question,
            document_set_id=request.document_set_id,
            document_id=request.document_id,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )

        graph_context = None
        if request.include_graph and request.document_set_id:
            graph_context = self.graph_retriever.retrieve(
                question=request.question,
                document_set_id=request.document_set_id,
                seed_entity_ids=retrieval_res.seed_entity_ids,
                hops=request.graph_hops,
            )

        built_context = self.context_builder.build(
            retrieval_result=retrieval_res,
            graph_context=graph_context,
        )

        if not built_context.has_evidence:
            return KnowledgeQueryResponse(
                question=request.question,
                document_set_id=request.document_set_id,
                answer=GroundedAnswerGenerator.INSUFFICIENT_EVIDENCE_MSG,
                grounded=False,
                insufficient_evidence=True,
                model_used="insufficient_evidence_guard",
                citations=[],
                retrieved_chunks=[],
                structured_knowledge=retrieval_res.structured_knowledge,
                graph_context=graph_context,
            )

        answer_text, model_used = self.answer_generator.generate(request.question, built_context)
        citation_res = self.citation_builder.build_citations(
            answer_text=answer_text,
            built_context=built_context,
            include_all_slots_if_unmarked=False,
        )

        insufficient = len(citation_res.citations) == 0
        if insufficient:
            answer_text = GroundedAnswerGenerator.INSUFFICIENT_EVIDENCE_MSG

        return KnowledgeQueryResponse(
            question=request.question,
            document_set_id=request.document_set_id,
            answer=answer_text,
            grounded=not insufficient,
            insufficient_evidence=insufficient,
            model_used=model_used,
            citations=citation_res.citations,
            sources=citation_res.citations,
            rejected_citation_markers=citation_res.rejected_markers,
            retrieved_chunks=retrieval_res.chunks,
            structured_knowledge=retrieval_res.structured_knowledge,
            graph_context=graph_context,
        )

    def get_graph(self, document_set_id: str) -> ReactFlowGraphResponse:
        """Return React Flow-compatible graph data for a document_set_id."""
        graph = self.graph_store.load(document_set_id)
        exported = self.graph_exporter.to_react_flow(graph, document_set_id=document_set_id)
        return ReactFlowGraphResponse(**exported)

    def get_document(self, document_id: str) -> DocumentDetailsResponse:
        """Return document metadata and preserved source evidence chunks."""
        doc = self.doc_repo.get_by_id(document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        evidence_chunks = self.evidence_store.get_for_document(document_id)
        return DocumentDetailsResponse(document=doc, evidence_chunks=evidence_chunks)

    def update_graph(self, request: GraphUpdateRequest) -> GraphUpdateResponse:
        """Incrementally update the NetworkX graph with resolved and validated evidence."""
        resolved_docs = self._augment_documents_from_evidence_store(
            document_set_id=request.document_set_id,
            documents=request.documents,
            extractions=request.extractions,
        )
        self._validate_requested_evidence_refs(
            documents=resolved_docs,
            extractions=request.extractions,
        )
        bundle = self._resolve_bundle(
            bundle=request.bundle,
            document_set_id=request.document_set_id,
            documents=resolved_docs,
            extractions=request.extractions,
        )
        validation = self.validator.validate(bundle, strict_evidence=request.strict_evidence)
        if not validation.is_valid:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"message": "OKF validation failed", "errors": validation.errors},
            )

        existing_graph = self.graph_store.load(request.document_set_id)
        updated_graph = self.graph_builder.build_from_bundle(bundle, existing_graph=existing_graph)
        snapshot = self.graph_store.save(request.document_set_id, updated_graph)
        exported = self.graph_exporter.to_react_flow(
            updated_graph, document_set_id=request.document_set_id
        )
        return GraphUpdateResponse(
            document_set_id=request.document_set_id,
            graph_nodes=updated_graph.number_of_nodes(),
            graph_edges=updated_graph.number_of_edges(),
            snapshot=snapshot,
            react_flow=ReactFlowGraphResponse(**exported),
        )

    def _augment_documents_from_evidence_store(
        self,
        document_set_id: str,
        documents: list[Any],
        extractions: list[Any],
    ) -> list[Any]:
        """Resolve stored chunks from EvidenceStore so incremental updates preserve evidence."""
        from knowledge.okf.schema import Document, DocumentChunk

        docs_by_id: dict[str, Document] = {d.document_id: d.model_copy(deep=True) for d in documents}
        known_chunk_ids = {c.chunk_id for d in docs_by_id.values() for c in d.chunks}

        stored_records = self.evidence_store.get_for_document_set(document_set_id)
        for ext in extractions:
            for rec in self.evidence_store.get_for_document(ext.document_id):
                if rec not in stored_records:
                    stored_records.append(rec)

        for rec in stored_records:
            doc = docs_by_id.get(rec.document_id)
            if doc is None:
                doc = Document(
                    document_id=rec.document_id,
                    document_set_id=rec.document_set_id,
                    file_name=rec.file_name,
                    title=rec.document_title,
                    authors=list(rec.citation_metadata.get("authors", [])),
                    year=rec.citation_metadata.get("year"),
                    chunks=[],
                )
                docs_by_id[rec.document_id] = doc
            if rec.chunk_id not in known_chunk_ids:
                doc.chunks.append(
                    DocumentChunk(
                        document_id=rec.document_id,
                        document_set_id=rec.document_set_id,
                        chunk_id=rec.chunk_id,
                        text=rec.original_passage,
                        page_number=rec.page_number,
                        file_name=rec.file_name,
                        section=rec.section,
                    )
                )
                known_chunk_ids.add(rec.chunk_id)

        return list(docs_by_id.values())

    @staticmethod
    def _validate_requested_evidence_refs(
        documents: list[Any],
        extractions: list[Any],
    ) -> None:
        """Reject nonexistent chunk_id references in graph update extractions."""
        valid_chunk_ids = {c.chunk_id for d in documents for c in d.chunks}
        missing: list[str] = []
        entity_fields = (
            "concepts",
            "research_problems",
            "objectives",
            "methodologies",
            "findings",
            "limitations",
            "research_gaps",
            "relationships",
        )
        for ext in extractions:
            for field in entity_fields:
                for item in getattr(ext, field, []):
                    if not isinstance(item, dict):
                        continue
                    refs = item.get("evidence_references") or item.get("evidence_refs") or []
                    if isinstance(refs, str):
                        refs = [refs]
                    for ref in refs:
                        if isinstance(ref, str) and ref.strip() not in valid_chunk_ids:
                            missing.append(ref.strip())
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "message": "Nonexistent evidence_references in graph update.",
                    "missing_chunk_ids": sorted(set(missing)),
                },
            )

    def _resolve_bundle(
        self,
        bundle: Optional[UnifiedKnowledgeBundle],
        document_set_id: Optional[str],
        documents: list[Any],
        extractions: list[Any],
    ) -> UnifiedKnowledgeBundle:
        if bundle is not None:
            return bundle
        if not document_set_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Either 'bundle' or 'document_set_id' with 'documents' must be provided.",
            )
        return self.knowledge_builder.build_bundle(
            document_set_id=document_set_id,
            documents=documents,
            extractions=extractions,
        )


def build_service_from_env() -> KnowledgeRAGService:
    """Build KnowledgeRAGService from environment variables (supports MOCK_MODE=true)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    mock_mode = os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}
    embedder = get_embedder(prefer_mock=mock_mode)
    vector_store = get_vector_store(mock_mode=mock_mode, vector_size=embedder.dimension)
    evidence_store = EvidenceStore(storage_dir=os.getenv("EVIDENCE_STORAGE_DIR", "./data/evidence"))
    mongo_db = get_mongo_database(mock_mode=mock_mode or None)

    snapshot_repo = GraphSnapshotRepository(mongo_db)
    graph_store = GraphStore(
        storage_dir=os.getenv("GRAPH_STORAGE_DIR", "./data/graphs"),
        snapshot_repo=snapshot_repo,
    )
    answer_generator = GroundedAnswerGenerator(mock_mode=mock_mode)

    return KnowledgeRAGService(
        vector_store=vector_store,
        evidence_store=evidence_store,
        graph_store=graph_store,
        mongo_db=mongo_db,
        embedder=embedder,
        answer_generator=answer_generator,
    )


def _get_service(request: Request) -> KnowledgeRAGService:
    svc: Optional[KnowledgeRAGService] = getattr(request.app.state, "knowledge_service", None)
    if svc is None:
        svc = build_service_from_env()
        request.app.state.knowledge_service = svc
    return svc


@router.post("/store", response_model=StoreKnowledgeResponse)
async def store_knowledge(
    payload: StoreKnowledgeRequest,
    request: Request,
) -> StoreKnowledgeResponse:
    """Store OKF knowledge, embeddings, graph snapshot, and metadata."""
    return _get_service(request).store(payload)


@router.post("/query", response_model=KnowledgeQueryResponse)
async def query_knowledge(
    payload: KnowledgeQueryRequest,
    request: Request,
) -> KnowledgeQueryResponse:
    """Answer a user question with grounded evidence and verified citations."""
    return _get_service(request).query(payload)


@router.get("/graph", response_model=ReactFlowGraphResponse)
async def get_knowledge_graph_query(
    request: Request,
    document_set_id: str = "default-set",
) -> ReactFlowGraphResponse:
    """Return React Flow-compatible knowledge graph using document_set_id query param."""
    return _get_service(request).get_graph(document_set_id)


@router.get("/graph/{document_set_id}", response_model=ReactFlowGraphResponse)
async def get_knowledge_graph(
    document_set_id: str,
    request: Request,
) -> ReactFlowGraphResponse:
    """Return React Flow-compatible knowledge graph for a document_set_id."""
    return _get_service(request).get_graph(document_set_id)


@router.get("/documents/{document_id}", response_model=DocumentDetailsResponse)
async def get_document_details(
    document_id: str,
    request: Request,
) -> DocumentDetailsResponse:
    """Return document metadata and original source evidence chunks."""
    return _get_service(request).get_document(document_id)


@router.post("/retrieve", response_model=KnowledgeRetrieveResponse)
async def retrieve_knowledge(
    payload: KnowledgeRetrieveRequest,
    request: Request,
) -> KnowledgeRetrieveResponse:
    """Retrieve grounded chunks, structured knowledge, and graph context for downstream agents."""
    return _get_service(request).retrieve(payload)


@router.post("/graph/update", response_model=GraphUpdateResponse)
async def update_knowledge_graph(
    payload: GraphUpdateRequest,
    request: Request,
) -> GraphUpdateResponse:
    """Incrementally update the knowledge graph for a document_set_id."""
    return _get_service(request).update_graph(payload)


def register_routes(
    app: FastAPI,
    service: Optional[KnowledgeRAGService] = None,
) -> FastAPI:
    """Register Member 3 knowledge routes on an existing FastAPI application."""
    if service is not None:
        app.state.knowledge_service = service
    app.include_router(router)
    return app


def create_app(service: Optional[KnowledgeRAGService] = None) -> FastAPI:
    """Create a standalone FastAPI app (for local dev/tests when no host app is passed)."""
    application = FastAPI(
        title="Rapid Knowledge Internalization - Knowledge & RAG API",
        version="1.0.0",
    )
    return register_routes(application, service=service)

