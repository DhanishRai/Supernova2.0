"""Deterministic builder for UnifiedKnowledgeBundle from Member 1 and Member 2 outputs."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Optional, Type, TypeVar

from knowledge.okf.schema import (
    Concept,
    Document,
    DocumentChunk,
    EvidenceReference,
    Finding,
    KnowledgeRelationship,
    Limitation,
    Member2ExtractionOutput,
    Methodology,
    Objective,
    ResearchGap,
    ResearchProblem,
    UnifiedKnowledgeBundle,
    _BaseKnowledgeEntity,
)

logger = logging.getLogger(__name__)

TEntity = TypeVar("TEntity", bound=_BaseKnowledgeEntity)


def make_stable_id(prefix: str, *parts: str) -> str:
    """Generate a deterministic, stable identifier from normalized string parts."""
    normalized = "|".join(p.strip().lower() for p in parts if p is not None)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


class KnowledgeBuilder:
    """Builds a multi-paper UnifiedKnowledgeBundle from Member 1 & Member 2 inputs."""

    _ENTITY_SPECS: tuple[tuple[str, str, Type[_BaseKnowledgeEntity]], ...] = (
        ("concepts", "concept", Concept),
        ("research_problems", "problem", ResearchProblem),
        ("objectives", "objective", Objective),
        ("methodologies", "method", Methodology),
        ("findings", "finding", Finding),
        ("limitations", "limitation", Limitation),
        ("research_gaps", "gap", ResearchGap),
    )

    def build_bundle(
        self,
        document_set_id: str,
        documents: list[Document],
        extractions: list[Member2ExtractionOutput],
    ) -> UnifiedKnowledgeBundle:
        """Assemble a UnifiedKnowledgeBundle supporting multiple papers in one document_set_id."""
        doc_by_id: dict[str, Document] = {d.document_id: d for d in documents}
        chunk_by_id: dict[str, DocumentChunk] = {
            c.chunk_id: c for d in documents for c in d.chunks
        }
        extraction_by_doc: dict[str, Member2ExtractionOutput] = {
            e.document_id: e for e in extractions
        }

        collected: dict[str, list[Any]] = {field: [] for field, _, _ in self._ENTITY_SPECS}
        seen_entity_ids: set[str] = set()
        name_to_id: dict[tuple[str, str], str] = {}
        global_name_to_id: dict[str, str] = {}

        # Index any top-level evidence_references supplied by Member 2
        top_evidence_by_id: dict[str, EvidenceReference] = {}
        for ext in extractions:
            for raw_ev in ext.evidence_references:
                ev = self._build_evidence_ref(raw_ev, ext.document_id, chunk_by_id)
                if ev is not None:
                    top_evidence_by_id[ev.evidence_id] = ev

        for doc_id, ext in extraction_by_doc.items():
            if doc_id not in doc_by_id:
                logger.warning("Extraction provided for unknown document_id '%s'.", doc_id)

            for field_name, prefix, model_cls in self._ENTITY_SPECS:
                raw_items = getattr(ext, field_name, [])
                for raw_item in raw_items:
                    entity = self._normalize_entity(
                        raw_item=raw_item,
                        prefix=prefix,
                        model_cls=model_cls,
                        document_set_id=document_set_id,
                        document_id=doc_id,
                        chunk_by_id=chunk_by_id,
                        top_evidence_by_id=top_evidence_by_id,
                    )
                    if entity is None:
                        continue
                    if entity.id not in seen_entity_ids:
                        seen_entity_ids.add(entity.id)
                        collected[field_name].append(entity)
                    norm_name = entity.name.strip().lower()
                    name_to_id[(doc_id, norm_name)] = entity.id
                    name_to_id[(doc_id, entity.id.lower())] = entity.id
                    global_name_to_id[norm_name] = entity.id
                    global_name_to_id[entity.id.lower()] = entity.id

        relationships: list[KnowledgeRelationship] = []
        seen_rel_ids: set[str] = set()
        for ext in extractions:
            for raw_rel in ext.relationships:
                rel = self._normalize_relationship(
                    raw_rel=raw_rel,
                    document_set_id=document_set_id,
                    document_id=ext.document_id,
                    name_to_id=name_to_id,
                    global_name_to_id=global_name_to_id,
                    chunk_by_id=chunk_by_id,
                    top_evidence_by_id=top_evidence_by_id,
                )
                if rel is None or rel.id in seen_rel_ids:
                    continue
                seen_rel_ids.add(rel.id)
                relationships.append(rel)

        return UnifiedKnowledgeBundle(
            document_set_id=document_set_id,
            documents=documents,
            concepts=collected["concepts"],
            research_problems=collected["research_problems"],
            objectives=collected["objectives"],
            methodologies=collected["methodologies"],
            findings=collected["findings"],
            limitations=collected["limitations"],
            research_gaps=collected["research_gaps"],
            relationships=relationships,
        )

    def _normalize_entity(
        self,
        raw_item: dict[str, Any] | str,
        prefix: str,
        model_cls: Type[TEntity],
        document_set_id: str,
        document_id: str,
        chunk_by_id: dict[str, DocumentChunk],
        top_evidence_by_id: dict[str, EvidenceReference],
    ) -> Optional[TEntity]:
        if isinstance(raw_item, str):
            name = raw_item.strip()
            if not name:
                return None
            entity_id = make_stable_id(prefix, document_set_id, document_id, name)
            return model_cls(
                id=entity_id,
                document_id=document_id,
                name=name,
                description=name,
            )

        name = str(
            raw_item.get("name")
            or raw_item.get("label")
            or raw_item.get("title")
            or raw_item.get("text")
            or ""
        ).strip()
        if not name:
            logger.warning("Skipping %s without name/label: %s", prefix, raw_item)
            return None

        description = str(raw_item.get("description") or raw_item.get("summary") or name).strip()
        entity_id = str(raw_item.get("id") or raw_item.get("item_id") or "").strip() or make_stable_id(
            prefix, document_set_id, document_id, name
        )

        ev_refs = self._resolve_evidence_list(
            raw_refs=raw_item.get("evidence_references") or raw_item.get("evidence_refs") or [],
            fallback_chunk_id=raw_item.get("chunk_id"),
            document_id=document_id,
            chunk_by_id=chunk_by_id,
            top_evidence_by_id=top_evidence_by_id,
        )

        confidence = max(0.0, min(1.0, float(raw_item.get("confidence", 1.0))))
        reserved = {
            "id",
            "item_id",
            "document_id",
            "name",
            "label",
            "title",
            "text",
            "description",
            "summary",
            "confidence",
            "evidence_references",
            "evidence_refs",
            "chunk_id",
            "entity_type",
        }
        attributes = {k: v for k, v in raw_item.items() if k not in reserved}

        return model_cls(
            id=entity_id,
            document_id=document_id,
            name=name,
            description=description,
            confidence=confidence,
            evidence_references=ev_refs,
            attributes=attributes,
        )

    def _normalize_relationship(
        self,
        raw_rel: dict[str, Any],
        document_set_id: str,
        document_id: str,
        name_to_id: dict[tuple[str, str], str],
        global_name_to_id: dict[str, str],
        chunk_by_id: dict[str, DocumentChunk],
        top_evidence_by_id: dict[str, EvidenceReference],
    ) -> Optional[KnowledgeRelationship]:
        raw_source = str(raw_rel.get("source_id") or raw_rel.get("source") or "").strip()
        raw_target = str(raw_rel.get("target_id") or raw_rel.get("target") or "").strip()
        rel_type = str(
            raw_rel.get("relationship_type")
            or raw_rel.get("relation_type")
            or raw_rel.get("type")
            or "RELATED_TO"
        ).strip().upper()

        if not raw_source or not raw_target:
            logger.warning("Skipping relationship missing source or target: %s", raw_rel)
            return None

        source_id = name_to_id.get(
            (document_id, raw_source.lower()),
            global_name_to_id.get(raw_source.lower(), raw_source),
        )
        target_id = name_to_id.get(
            (document_id, raw_target.lower()),
            global_name_to_id.get(raw_target.lower(), raw_target),
        )

        rel_id = str(raw_rel.get("id") or raw_rel.get("relationship_id") or "").strip() or make_stable_id(
            "rel", document_set_id, document_id, source_id, rel_type, target_id
        )

        ev_refs = self._resolve_evidence_list(
            raw_refs=raw_rel.get("evidence_references") or raw_rel.get("evidence_refs") or [],
            fallback_chunk_id=raw_rel.get("chunk_id"),
            document_id=document_id,
            chunk_by_id=chunk_by_id,
            top_evidence_by_id=top_evidence_by_id,
        )

        return KnowledgeRelationship(
            id=rel_id,
            source_id=source_id,
            target_id=target_id,
            relationship_type=rel_type,
            description=raw_rel.get("description"),
            weight=float(raw_rel.get("weight", 1.0)),
            document_id=document_id,
            evidence_references=ev_refs,
        )

    def _resolve_evidence_list(
        self,
        raw_refs: Any,
        fallback_chunk_id: Any,
        document_id: str,
        chunk_by_id: dict[str, DocumentChunk],
        top_evidence_by_id: dict[str, EvidenceReference],
    ) -> list[EvidenceReference]:
        if isinstance(raw_refs, (str, dict)):
            items = [raw_refs]
        else:
            items = list(raw_refs)

        if fallback_chunk_id and fallback_chunk_id not in items:
            items.append(str(fallback_chunk_id))

        resolved: list[EvidenceReference] = []
        seen: set[str] = set()
        for entry in items:
            ev: Optional[EvidenceReference] = None
            if isinstance(entry, str):
                ref_key = entry.strip()
                if ref_key in top_evidence_by_id:
                    ev = top_evidence_by_id[ref_key]
                elif ref_key in chunk_by_id:
                    chunk = chunk_by_id[ref_key]
                    ev = self._build_evidence_ref(
                        {
                            "document_id": chunk.document_id,
                            "chunk_id": chunk.chunk_id,
                            "page_number": chunk.page_number,
                            "original_passage": chunk.text,
                            "file_name": chunk.file_name,
                            "section": chunk.section,
                        },
                        document_id,
                        chunk_by_id,
                    )
            elif isinstance(entry, dict):
                ev = self._build_evidence_ref(entry, document_id, chunk_by_id)

            if ev is not None and ev.evidence_id not in seen:
                seen.add(ev.evidence_id)
                resolved.append(ev)

        return resolved

    def _build_evidence_ref(
        self,
        raw_ev: dict[str, Any],
        default_doc_id: str,
        chunk_by_id: dict[str, DocumentChunk],
    ) -> Optional[EvidenceReference]:
        chunk_id = str(raw_ev.get("chunk_id") or "").strip()
        chunk = chunk_by_id.get(chunk_id)
        doc_id = str(raw_ev.get("document_id") or (chunk.document_id if chunk else default_doc_id)).strip()
        passage = str(
            raw_ev.get("original_passage")
            or raw_ev.get("quote")
            or raw_ev.get("passage")
            or (chunk.text if chunk else "")
        ).strip()
        page_number = raw_ev.get("page_number") or (chunk.page_number if chunk else None)

        if not chunk_id or not doc_id or not passage or page_number is None:
            logger.warning("Skipping incomplete evidence reference: %s", raw_ev)
            return None

        ev_id = str(raw_ev.get("evidence_id") or "").strip() or make_stable_id(
            "ev", doc_id, chunk_id, str(page_number), passage
        )
        return EvidenceReference(
            evidence_id=ev_id,
            document_id=doc_id,
            chunk_id=chunk_id,
            page_number=int(page_number),
            original_passage=passage,
            file_name=raw_ev.get("file_name") or (chunk.file_name if chunk else None),
            section=raw_ev.get("section") or (chunk.section if chunk else None),
            char_start=raw_ev.get("char_start"),
            char_end=raw_ev.get("char_end"),
        )
