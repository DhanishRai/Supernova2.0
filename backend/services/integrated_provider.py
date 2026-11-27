"""Integrated DocumentProvider connecting Member 1 document storage to Member 2 AI agents."""

from __future__ import annotations

import logging
from typing import Sequence

from backend.database import DatabaseManager, db_manager
from backend.services.document_service import DocumentService
from member2_ai.agents.schemas import DocumentChunk as AgentDocumentChunk, ExtractedKnowledge
from member2_ai.api.dependencies import DocumentSetNotFoundError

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
            all_docs = self._doc_service.list_documents(limit=50)
            target_ids = [d.document_id for d in all_docs]

        if not target_ids:
            raise DocumentSetNotFoundError(f"No documents found for set '{document_set_id}'")

        agent_chunks: list[AgentDocumentChunk] = []
        for doc_id in target_ids:
            chunks = self._doc_service.get_chunks(doc_id)
            for c in chunks:
                agent_chunks.append(
                    AgentDocumentChunk(
                        document_id=c.document_id,
                        chunk_id=c.chunk_id,
                        text=c.text,
                        page=c.page_start,
                    )
                )

        if not agent_chunks:
            # Check if knowledge_storage evidence store has them
            try:
                from knowledge_storage.knowledge.evidence.evidence_store import EvidenceStore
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
            from knowledge_storage.knowledge.mongo.repositories import (
                KnowledgeBundleRepository,
                get_mongo_database,
            )
            db = get_mongo_database(mock_mode=True)
            repo = KnowledgeBundleRepository(db)
            bundle_rec = repo.get_by_id(document_set_id)
            if bundle_rec and bundle_rec.bundle_data:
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
                from member2_ai.agents.schemas import Finding, SourceReference
                target_ids = list(document_ids or [])
                if not target_ids:
                    all_docs = self._doc_service.list_documents(limit=50)
                    target_ids = [d.document_id for d in all_docs]

                synth_results: list[ExtractedKnowledge] = []
                for doc_id in target_ids:
                    doc_rec = self._doc_service.get_document(doc_id)
                    chunks = self._doc_service.get_chunks(doc_id)
                    if chunks:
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
                                findings=findings,
                            )
                        )
                if synth_results:
                    return synth_results
            except Exception as exc:
                logger.debug("Synthesized extraction fallback error: %s", exc)

        return []
