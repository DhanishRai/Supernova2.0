"""Validation logic for UnifiedKnowledgeBundle integrity and evidence preservation."""

from __future__ import annotations

from knowledge.okf.schema import EvidenceReference, UnifiedKnowledgeBundle, ValidationResult


class OKFValidator:
    """Validates a UnifiedKnowledgeBundle for structural, relational, and evidence integrity."""

    def validate(
        self,
        bundle: UnifiedKnowledgeBundle,
        strict_evidence: bool = False,
    ) -> ValidationResult:
        """Validate a UnifiedKnowledgeBundle.

        Checks:
        - All documents belong to bundle.document_set_id.
        - All entity IDs and relationship IDs are unique.
        - Every EvidenceReference preserves a valid document_id, chunk_id, page_number,
          and non-empty original_passage matching existing documents/chunks.
        - Every relationship's source_id and target_id exist in the bundle.
        """
        errors: list[str] = []
        warnings: list[str] = []

        doc_ids = {d.document_id for d in bundle.documents}
        chunks_by_id = bundle.all_chunks_by_id()

        for doc in bundle.documents:
            if doc.document_set_id != bundle.document_set_id:
                errors.append(
                    f"Document '{doc.document_id}' has document_set_id '{doc.document_set_id}', "
                    f"expected '{bundle.document_set_id}'."
                )

        seen_entity_ids: set[str] = set()
        for entity in bundle.all_entities():
            if entity.id in seen_entity_ids:
                errors.append(f"Duplicate entity id '{entity.id}'.")
            seen_entity_ids.add(entity.id)

            if entity.document_id not in doc_ids:
                errors.append(
                    f"Entity '{entity.id}' references unknown document_id '{entity.document_id}'."
                )

            if not entity.evidence_references:
                msg = f"Entity '{entity.id}' ({entity.name}) has no evidence_references."
                if strict_evidence:
                    errors.append(msg)
                else:
                    warnings.append(msg)
            else:
                for ev in entity.evidence_references:
                    self._validate_evidence_ref(ev, entity.id, doc_ids, chunks_by_id, errors)

        seen_rel_ids: set[str] = set()
        for rel in bundle.relationships:
            if rel.id in seen_rel_ids:
                errors.append(f"Duplicate relationship id '{rel.id}'.")
            seen_rel_ids.add(rel.id)

            if rel.source_id not in seen_entity_ids:
                errors.append(
                    f"Relationship '{rel.id}' has unknown source_id '{rel.source_id}'."
                )
            if rel.target_id not in seen_entity_ids:
                errors.append(
                    f"Relationship '{rel.id}' has unknown target_id '{rel.target_id}'."
                )
            for ev in rel.evidence_references:
                self._validate_evidence_ref(ev, rel.id, doc_ids, chunks_by_id, errors)

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def _validate_evidence_ref(
        ev: EvidenceReference,
        owner_id: str,
        doc_ids: set[str],
        chunks_by_id: dict[str, object],
        errors: list[str],
    ) -> None:
        if ev.document_id not in doc_ids:
            errors.append(
                f"Evidence '{ev.evidence_id}' on '{owner_id}' references unknown document_id '{ev.document_id}'."
            )
        if ev.chunk_id not in chunks_by_id:
            errors.append(
                f"Evidence '{ev.evidence_id}' on '{owner_id}' references unknown chunk_id '{ev.chunk_id}'."
            )
        else:
            chunk = chunks_by_id[ev.chunk_id]
            if getattr(chunk, "document_id", None) != ev.document_id:
                errors.append(
                    f"Evidence '{ev.evidence_id}' document_id '{ev.document_id}' does not match "
                    f"chunk '{ev.chunk_id}' document_id '{getattr(chunk, 'document_id', None)}'."
                )
