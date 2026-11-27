"""Original source evidence store preserving verifiable citation metadata."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from knowledge.okf.schema import Document, UnifiedKnowledgeBundle

logger = logging.getLogger(__name__)


class StoredEvidenceRecord(BaseModel):
    """Complete source evidence record preserving original passage and citation metadata."""

    document_id: str = Field(..., min_length=1)
    document_title: Optional[str] = None
    document_set_id: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    file_name: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    section: Optional[str] = None
    original_passage: str = Field(..., min_length=1)
    citation_metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceStore:
    """Stores and retrieves original source evidence without fabricating citations."""

    def __init__(self, storage_dir: Optional[str | Path] = None) -> None:
        self._storage_dir: Optional[Path] = (
            Path(storage_dir)
            if storage_dir is not None
            else (
                Path(os.getenv("EVIDENCE_STORAGE_DIR", "./data/evidence"))
                if os.getenv("EVIDENCE_STORAGE_DIR")
                else None
            )
        )
        self._records_by_chunk: dict[str, StoredEvidenceRecord] = {}
        self._evidence_id_to_chunk_id: dict[str, str] = {}
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._load_from_disk()

    def ingest_documents(self, documents: list[Document]) -> int:
        """Persist all chunks from Step 1 Document models with full citation metadata."""
        count = 0
        for doc in documents:
            doc_title = doc.title or doc.file_name
            for chunk in doc.chunks:
                record = StoredEvidenceRecord(
                    document_id=doc.document_id,
                    document_title=doc_title,
                    document_set_id=doc.document_set_id,
                    chunk_id=chunk.chunk_id,
                    file_name=chunk.file_name,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    original_passage=chunk.text,
                    citation_metadata={
                        "title": doc_title,
                        "authors": list(doc.authors),
                        "year": doc.year,
                        "file_name": chunk.file_name,
                        "page_number": chunk.page_number,
                        "section": chunk.section,
                    },
                )
                self._records_by_chunk[chunk.chunk_id] = record
                count += 1
        self._persist()
        logger.debug("Ingested %d evidence chunk records.", count)
        return count

    def ingest_bundle(self, bundle: UnifiedKnowledgeBundle) -> int:
        """Ingest all documents and index evidence_id -> chunk_id mappings from a bundle."""
        count = self.ingest_documents(bundle.documents)
        for entity in bundle.all_entities():
            for ev in entity.evidence_references:
                if ev.chunk_id in self._records_by_chunk:
                    self._evidence_id_to_chunk_id[ev.evidence_id] = ev.chunk_id
        for rel in bundle.relationships:
            for ev in rel.evidence_references:
                if ev.chunk_id in self._records_by_chunk:
                    self._evidence_id_to_chunk_id[ev.evidence_id] = ev.chunk_id
        self._persist()
        return count

    def get_by_chunk_id(self, chunk_id: str) -> Optional[StoredEvidenceRecord]:
        """Retrieve original evidence by chunk_id; returns None if not stored."""
        return self._records_by_chunk.get(chunk_id)

    def get_by_evidence_id(self, evidence_id: str) -> Optional[StoredEvidenceRecord]:
        """Retrieve original evidence by evidence_id; returns None if not stored."""
        chunk_id = self._evidence_id_to_chunk_id.get(evidence_id)
        if chunk_id is None:
            return None
        return self._records_by_chunk.get(chunk_id)

    def get_many_by_chunk_ids(self, chunk_ids: list[str]) -> list[StoredEvidenceRecord]:
        """Retrieve multiple evidence records in order, skipping unknown IDs."""
        seen: set[str] = set()
        results: list[StoredEvidenceRecord] = []
        for cid in chunk_ids:
            if cid in seen:
                continue
            seen.add(cid)
            rec = self._records_by_chunk.get(cid)
            if rec is not None:
                results.append(rec)
        return results

    def get_for_document(self, document_id: str) -> list[StoredEvidenceRecord]:
        """Return all stored evidence records for a document sorted by page_number."""
        matches = [r for r in self._records_by_chunk.values() if r.document_id == document_id]
        return sorted(matches, key=lambda r: (r.page_number, r.chunk_id))

    def get_for_document_set(self, document_set_id: str) -> list[StoredEvidenceRecord]:
        """Return all stored evidence records for a document_set_id."""
        matches = [
            r for r in self._records_by_chunk.values() if r.document_set_id == document_set_id
        ]
        return sorted(matches, key=lambda r: (r.document_id, r.page_number, r.chunk_id))

    def verify_passage(self, chunk_id: str, passage: str) -> bool:
        """Verify that a passage actually exists in the stored original chunk text."""
        record = self._records_by_chunk.get(chunk_id)
        if record is None or not passage.strip():
            return False
        norm_passage = " ".join(passage.lower().split())
        norm_original = " ".join(record.original_passage.lower().split())
        return norm_passage in norm_original

    def _persist(self) -> None:
        if self._storage_dir is None:
            return
        payload = {
            "chunks": {
                cid: rec.model_dump(mode="json")
                for cid, rec in self._records_by_chunk.items()
            },
            "evidence_map": self._evidence_id_to_chunk_id,
        }
        path = self._storage_dir / "evidence_store.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_from_disk(self) -> None:
        assert self._storage_dir is not None
        path = self._storage_dir / "evidence_store.json"
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            for cid, data in raw.get("chunks", {}).items():
                self._records_by_chunk[cid] = StoredEvidenceRecord.model_validate(data)
            self._evidence_id_to_chunk_id = dict(raw.get("evidence_map", {}))
        except Exception as exc:
            logger.warning("Failed to load EvidenceStore from %s: %s", path, exc)

