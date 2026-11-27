"""Verified citation builder and grounded Gemini answering component."""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

from pydantic import BaseModel, Field

from knowledge.evidence.evidence_store import EvidenceStore
from rag.context_builder import BuiltContext

logger = logging.getLogger(__name__)

_CITATION_MARKER_RE = re.compile(r"\[(E\d+)\]")


class VerifiedCitation(BaseModel):
    """A citation strictly verified against EvidenceStore."""

    marker: str
    document_id: str
    document_title: Optional[str] = None
    document_set_id: str
    chunk_id: str
    file_name: str
    page_number: int
    section: Optional[str] = None
    original_passage: str
    score: float


class CitationResult(BaseModel):
    """Verified citations and any rejected ungrounded markers."""

    citations: list[VerifiedCitation] = Field(default_factory=list)
    rejected_markers: list[str] = Field(default_factory=list)


class CitationBuilder:
    """Extracts and verifies citations so no citation is ever invented."""

    def __init__(self, evidence_store: EvidenceStore) -> None:
        self._evidence_store = evidence_store

    def build_citations(
        self,
        answer_text: str,
        built_context: BuiltContext,
        include_all_slots_if_unmarked: bool = False,
    ) -> CitationResult:
        """Map [E#] markers strictly to verified EvidenceStore records."""
        markers = _CITATION_MARKER_RE.findall(answer_text)
        seen: set[str] = set()
        citations: list[VerifiedCitation] = []
        rejected: list[str] = []

        for marker in markers:
            if marker in seen:
                continue
            seen.add(marker)

            slot = built_context.slots.get(marker)
            if slot is None:
                logger.warning("Rejected fabricated/unknown citation marker [%s].", marker)
                rejected.append(marker)
                continue

            stored = self._evidence_store.get_by_chunk_id(slot.evidence.chunk_id)
            if stored is None:
                logger.warning("Rejected marker [%s]: chunk '%s' missing from EvidenceStore.", marker, slot.evidence.chunk_id)
                rejected.append(marker)
                continue

            citations.append(
                VerifiedCitation(
                    marker=marker,
                    document_id=stored.document_id,
                    document_title=stored.document_title,
                    document_set_id=stored.document_set_id,
                    chunk_id=stored.chunk_id,
                    file_name=stored.file_name,
                    page_number=stored.page_number,
                    section=stored.section,
                    original_passage=stored.original_passage,
                    score=slot.score,
                )
            )

        if not citations and include_all_slots_if_unmarked and built_context.slots:
            for marker, slot in built_context.slots.items():
                stored = self._evidence_store.get_by_chunk_id(slot.evidence.chunk_id)
                if stored is None:
                    continue
                citations.append(
                    VerifiedCitation(
                        marker=marker,
                        document_id=stored.document_id,
                        document_title=stored.document_title,
                        document_set_id=stored.document_set_id,
                        chunk_id=stored.chunk_id,
                        file_name=stored.file_name,
                        page_number=stored.page_number,
                        section=stored.section,
                        original_passage=stored.original_passage,
                        score=slot.score,
                    )
                )

        return CitationResult(citations=citations, rejected_markers=rejected)


class GroundedAnswerGenerator:
    """Generates strictly grounded answers using Gemini API (or mock extractive synthesis)."""

    INSUFFICIENT_EVIDENCE_MSG = (
        "Insufficient evidence in the indexed knowledge base to answer this question."
    )

    SYSTEM_INSTRUCTION = (
        "You are a grounded research assistant. Answer ONLY using the provided "
        "ORIGINAL SOURCE EVIDENCE and KNOWLEDGE GRAPH CONTEXT. "
        "Every factual claim MUST include an inline citation marker such as [E1] or [E2]. "
        "Never invent facts or citations. If the evidence does not support an answer, "
        "respond exactly that there is insufficient evidence."
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        mock_mode: Optional[bool] = None,
    ) -> None:
        self._api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self._model = model or os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")
        self._mock_mode = (
            mock_mode
            if mock_mode is not None
            else os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}
        )

    def generate(self, question: str, built_context: BuiltContext) -> tuple[str, str]:
        """Generate a grounded answer and return (answer_text, model_used)."""
        if not built_context.has_evidence:
            return self.INSUFFICIENT_EVIDENCE_MSG, "insufficient_evidence_guard"

        if (
            not self._mock_mode
            and self._api_key
            and self._api_key != "your_gemini_api_key_here"
        ):
            try:
                from google import genai

                client = genai.Client(api_key=self._api_key)
                prompt = (
                    f"{self.SYSTEM_INSTRUCTION}\n\n"
                    f"{built_context.prompt_context}\n\n"
                    f"Question: {question}\n\n"
                    "Grounded Answer with [E#] citations:"
                )
                response = client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                )
                text = (response.text or "").strip()
                if text:
                    return text, self._model
            except Exception as exc:
                logger.warning("Gemini generation failed (%s); using grounded extractive fallback.", exc)

        # Deterministic grounded extractive synthesis for mock mode / offline fallback
        lines = ["Based on the retrieved source evidence:"]
        for marker, slot in list(built_context.slots.items())[:3]:
            passage = " ".join(slot.evidence.original_passage.split())
            if len(passage) > 220:
                passage = passage[:217] + "..."
            lines.append(f"- {passage} [{marker}]")
        return "\n".join(lines), "mock_grounded_synthesizer"

