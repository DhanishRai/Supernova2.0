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
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "in", "into", "is", "it",
    "its", "may", "might", "of", "on", "or", "should", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would",
})


def _stem_token(token: str) -> str:
    """Lightweight deterministic stemmer for keyword overlap checks."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_stems(text: str) -> set[str]:
    tokens = _WORD_RE.findall(text.lower())
    return {_stem_token(t) for t in tokens if t not in _STOP_WORDS and len(t) > 1}


def _clause_supported(clause_stems: set[str], passage_stems: set[str]) -> bool:
    if not clause_stems:
        return False
    overlap = clause_stems & passage_stems
    if not overlap:
        return False
    coverage = len(overlap) / len(clause_stems)
    if len(clause_stems) >= 5:
        return coverage >= 0.45 and len(overlap) >= 3
    if len(clause_stems) >= 3:
        return coverage >= 0.50 and len(overlap) >= 2
    return coverage >= 0.50


def passage_supports_question(question: str, passage: str) -> bool:
    """Verify that a passage actually covers the central claim/terms of the question.

    Semantic vector similarity alone is insufficient: a passage that only shares
    one or two peripheral terms (e.g. 'fraud rings') without addressing the core
    subject/mechanism (e.g. 'Heterogeneous Graph Neural Networks detect') must
    not be treated as supporting evidence. Compound questions joined by 'and'
    are checked per clause so multi-document synthesis remains supported.
    """
    p_stems = _content_stems(passage)
    if not p_stems:
        return False

    q_stems = _content_stems(question)
    if _clause_supported(q_stems, p_stems):
        return True

    clauses = [c.strip() for c in re.split(r"\band\b|;", question, flags=re.IGNORECASE) if c.strip()]
    if len(clauses) > 1:
        return any(_clause_supported(_content_stems(clause), p_stems) for clause in clauses)
    return False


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
        "Insufficient evidence: the retrieved source passages do not contain enough "
        "factual support to answer the central claim of this question."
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
        self._model = model or os.getenv("GEMINI_GENERATION_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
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

        # Deterministic grounded extractive synthesis for mock mode / offline fallback:
        # only include passages that actually support the question's central terms.
        supported_slots = [
            (marker, slot)
            for marker, slot in built_context.slots.items()
            if passage_supports_question(question, slot.evidence.original_passage)
        ]
        if not supported_slots:
            return self.INSUFFICIENT_EVIDENCE_MSG, "insufficient_evidence_guard"

        lines = ["Based on the retrieved source evidence:"]
        for marker, slot in supported_slots[:3]:
            passage = " ".join(slot.evidence.original_passage.split())
            if len(passage) > 220:
                passage = passage[:217] + "..."
            lines.append(f"- {passage} [{marker}]")
        return "\n".join(lines), "mock_grounded_synthesizer"

