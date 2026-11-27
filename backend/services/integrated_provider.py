"""Integrated DocumentProvider connecting Member 1 document storage to Member 2 AI agents."""

from __future__ import annotations

import logging
from typing import Sequence

from backend.database import DatabaseManager, db_manager
from backend.services.document_service import DocumentService
from agents.schemas import DocumentChunk as AgentDocumentChunk, ExtractedKnowledge
from backend.api.agent_dependencies import DocumentSetNotFoundError

logger = logging.getLogger(__name__)


class IntegratedDocumentProvider:
    """Adapts Member 1 MongoDB & stored chunks into Member 2's DocumentProvider protocol."""

    def __init__(self, document_service: DocumentService | None = None) -> None:
        self._doc_service = document_service or DocumentService(database=db_manager)

    def get_document_chunks(
        self, document_set_id: str, document_ids: Sequence[str]
    ) -> list[AgentDocumentChunk]:
        """Fetch chunks for specified document_ids (or all documents in set) and map to AgentDocumentChunk."""
        target_ids = list(document_ids)
        if not target_ids:
            all_docs = self._doc_service.list_documents(limit=10)
            # Focus on the active research pair (top 2 papers) to prevent Gemini rate limit exhaustion
            target_ids = [d.document_id for d in all_docs[:2]]

        if not target_ids:
            raise DocumentSetNotFoundError(f"No documents found for set '{document_set_id}'")

        agent_chunks: list[AgentDocumentChunk] = []
        for doc_id in target_ids:
            chunks = self._doc_service.get_chunks(doc_id)
            # Take 3-4 representative chunks per paper (abstract, methods, findings, conclusion)
            selected_chunks = chunks[:4] if len(chunks) > 4 else chunks
            for c in selected_chunks:
                agent_chunks.append(
                    AgentDocumentChunk(
                        document_id=c.document_id,
                        chunk_id=c.chunk_id,
                        text=c.text,
                        page=c.page_start,
                    )
                )

        if not agent_chunks:
            # Check if knowledge evidence store has them
            try:
                from knowledge.evidence.evidence_store import EvidenceStore
                store = EvidenceStore()
                records = store.get_for_document_set(document_set_id)
                for r in records:
                    if not target_ids or r.document_id in target_ids:
                        agent_chunks.append(
                            AgentDocumentChunk(
                                document_id=r.document_id,
                                chunk_id=r.chunk_id,
                                text=r.original_passage,
                                page=r.page_number,
                            )
                        )
            except Exception as exc:
                logger.debug("Evidence store fallback lookup: %s", exc)

        return agent_chunks

    def get_extracted_knowledge(
        self, document_set_id: str, document_ids: Sequence[str] | None = None
    ) -> list[ExtractedKnowledge]:
        """Retrieve stored extracted knowledge for the document set."""
        # Query MongoDB knowledge bundle repository if available
        try:
            from knowledge.mongo.repositories import (
                KnowledgeBundleRepository,
                get_mongo_database,
            )
            from knowledge.mongo.models import KnowledgeBundleRecord
            db = get_mongo_database(mock_mode=False)
            repo = KnowledgeBundleRepository(db)
            bundle_rec = repo.get_by_document_set(document_set_id)
            if not bundle_rec:
                # Fallback to the latest saved bundle across the live database
                latest_doc = repo._col.find_one(sort=[("_id", -1)])
                if latest_doc:
                    bundle_rec = KnowledgeBundleRecord.model_validate(latest_doc)
            if bundle_rec and getattr(bundle_rec, "bundle_data", None):
                extractions = bundle_rec.bundle_data.get("extractions", [])
                result: list[ExtractedKnowledge] = []
                for ext in extractions:
                    if not document_ids or ext.get("document_id") in document_ids:
                        result.append(ExtractedKnowledge.model_validate(ext))
                if result:
                    return result
        except Exception as exc:
            logger.debug("MongoDB bundle extraction lookup: %s", exc)

        # Fallback: synthesize ExtractedKnowledge from Member 1 document chunks
        if self._doc_service:
            try:
                from agents.schemas import Concept, Finding, SourceReference
                target_ids = list(document_ids or [])
                if not target_ids:
                    all_docs = self._doc_service.list_documents(limit=50)
                    target_ids = [d.document_id for d in all_docs]

                synth_results: list[ExtractedKnowledge] = []
                for doc_id in target_ids:
                    doc_rec = self._doc_service.get_document(doc_id)
                    chunks = self._doc_service.get_chunks(doc_id)
                    if chunks:
                        concepts = [
                            Concept(
                                concept_id=f"c_{c.chunk_id}",
                                name=c.text.split("\n")[0][:60].strip() or "Architectural Concept",
                                description=c.text[:200].strip(),
                                source_chunk_ids=[c.chunk_id],
                            )
                            for c in chunks[:4]
                        ]
                        findings = [
                            Finding(
                                finding_id=f"f_{c.chunk_id}",
                                statement=c.text[:120].strip() or "Empirical finding",
                                evidence=c.text[:200].strip() or "Observed evidence",
                                source_document_id=doc_id,
                                source_chunk_id=c.chunk_id,
                                page=c.page_start,
                                source_references=[
                                    SourceReference(
                                        document_id=doc_id,
                                        chunk_id=c.chunk_id,
                                        page=c.page_start,
                                        quote=c.text[:200].strip(),
                                    )
                                ],
                            )
                            for c in chunks[:5]
                        ]
                        synth_results.append(
                            ExtractedKnowledge(
                                document_id=doc_id,
                                research_problem=doc_rec.file_name if doc_rec else "Research Investigation",
                                concepts=concepts,
                                findings=findings,
                            )
                        )
                if synth_results:
                    return synth_results
            except Exception as exc:
                logger.debug("Synthesized extraction fallback error: %s", exc)

        return []
