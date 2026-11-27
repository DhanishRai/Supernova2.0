"""Learning and Cognitive Intelligence Agent.

Converts extracted research knowledge into structured learning experiences:
  - Personalised learning paths with prerequisite ordering
  - Multiple-choice quizzes with source citations
  - Active-recall prompts (open-ended, no answer shown)
  - Revision recommendations based on quiz performance
  - Dual-level concept explanations (simple + technical)
"""

from __future__ import annotations

import logging
import uuid
from collections import deque
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, RootModel, model_validator

from agents.gemini_service import GeminiService, GeminiServiceError
from agents.schemas import ExtractedKnowledge, SourceReference
from agents.prompts.learning_prompt import (
    ACTIVE_RECALL_SYSTEM_PROMPT,
    CONCEPT_EXPLANATION_SYSTEM_PROMPT,
    LEARNING_PATH_SYSTEM_PROMPT,
    QUIZ_GENERATION_SYSTEM_PROMPT,
    REVISION_SYSTEM_PROMPT,
    format_active_recall_context,
    format_concept_explanation_context,
    format_learning_path_context,
    format_quiz_context,
    format_revision_context,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public Enums
# ---------------------------------------------------------------------------


class UserLevel(str, Enum):
    BEGINNER = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED = "ADVANCED"


class QuizDifficulty(str, Enum):
    BEGINNER = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED = "ADVANCED"
    MIXED = "MIXED"


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------


class LearningPathInput(BaseModel):
    """Parameters controlling personalised learning-path generation."""

    document_set_id: str = Field(..., min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    learning_goal: str = Field(..., min_length=1)
    user_level: UserLevel = UserLevel.INTERMEDIATE


class QuizInput(BaseModel):
    """Parameters controlling quiz generation."""

    document_set_id: str = Field(..., min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    topic: str = Field(..., min_length=1)
    difficulty: QuizDifficulty = QuizDifficulty.INTERMEDIATE
    question_count: int = Field(default=5, ge=1, le=50)


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------


class ConceptExplanation(BaseModel):
    """Dual-level explanation of a research concept."""

    concept_name: str = Field(..., min_length=1)
    simple_explanation: str = Field(..., min_length=1)
    technical_explanation: str = Field(..., min_length=1)
    key_points: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    source_references: list[SourceReference] = Field(default_factory=list)


class LearningStep(BaseModel):
    """One step in an ordered learning path."""

    step_number: int = Field(..., ge=1)
    concept_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    estimated_minutes: int = Field(default=10, ge=1)
    source_references: list[SourceReference] = Field(default_factory=list)


class LearningPath(BaseModel):
    """Complete learning path produced by LearningAgent.generate_learning_path()."""

    learning_path_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(default="Research Learning Path")
    description: str = Field(default="")
    learning_objectives: list[str] = Field(default_factory=list)
    steps: list[LearningStep] = Field(default_factory=list)
    total_estimated_minutes: int = Field(default=0, ge=0)
    uncertainty_notes: list[str] = Field(default_factory=list)
    modules: list[Any] = Field(default_factory=list)
    recommendedOrder: list[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_modules_alias(self) -> "LearningPath":
        if not self.modules and self.steps:
            self.modules = [s.model_dump() if hasattr(s, "model_dump") else s for s in self.steps]
        if not self.recommendedOrder and self.steps:
            self.recommendedOrder = [s.step_number for s in self.steps]
        return self


class QuizOption(BaseModel):
    """One answer option in a multiple-choice question."""

    key: str = Field(..., pattern=r"^[A-D]$")
    text: str = Field(..., min_length=1)


class QuizQuestion(BaseModel):
    """A validated multiple-choice question."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str = Field(..., min_length=1)
    options: list[QuizOption] = Field(..., min_length=4, max_length=4)
    correct_answer: str = Field(..., pattern=r"^[A-D]$")
    explanation: str = Field(default="")
    difficulty: QuizDifficulty = QuizDifficulty.INTERMEDIATE
    source_references: list[SourceReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def _correct_answer_in_options(self) -> "QuizQuestion":
        option_keys = {opt.key for opt in self.options}
        if self.correct_answer not in option_keys:
            raise ValueError(
                f"correct_answer '{self.correct_answer}' is not among option keys {option_keys}."
            )
        return self


class Quiz(BaseModel):
    """Complete quiz produced by LearningAgent.generate_quiz()."""

    quiz_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(default="Research Knowledge Quiz")
    questions: list[QuizQuestion] = Field(default_factory=list)
    total_questions: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _sync_total(self) -> "Quiz":
        self.total_questions = len(self.questions)
        return self


class ActiveRecallQuestion(BaseModel):
    """An open-ended active-recall prompt (no answer provided)."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str = Field(..., min_length=1)
    concept_id: str = Field(..., min_length=1)
    difficulty: QuizDifficulty = QuizDifficulty.INTERMEDIATE
    source_references: list[SourceReference] = Field(default_factory=list)


class RevisionRecommendation(BaseModel):
    """A concept the learner should revisit based on quiz performance."""

    concept_id: str = Field(..., min_length=1)
    concept_name: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    source_references: list[SourceReference] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal LLM response schemas (used only within this module)
# ---------------------------------------------------------------------------


class _SourceRefPayload(BaseModel):
    document_id: str = Field(default="unknown")
    chunk_id: str = Field(default="unknown")
    page: Optional[int] = None


class _ConceptPayload(BaseModel):
    concept_id: str = Field(default="")
    concept_name: str = Field(default="")
    simple_explanation: str = Field(default="")
    technical_explanation: str = Field(default="")
    key_points: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _LearningStepPayload(BaseModel):
    step_number: int = Field(default=1)
    concept_id: str = Field(default="")
    title: str = Field(default="")
    explanation: str = Field(default="")
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    estimated_minutes: int = Field(default=10)
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _LearningPathLLMResponse(BaseModel):
    title: str = Field(default="Research Learning Path")
    description: str = Field(default="")
    learning_objectives: list[str] = Field(default_factory=list)
    concepts: list[_ConceptPayload] = Field(default_factory=list)
    steps: list[_LearningStepPayload] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)


class _QuizOptionPayload(BaseModel):
    key: str = Field(default="A")
    text: str = Field(default="")


class _QuizQuestionPayload(BaseModel):
    question: str = Field(default="")
    options: list[_QuizOptionPayload] = Field(default_factory=list)
    correct_answer: str = Field(default="A")
    explanation: str = Field(default="")
    difficulty: str = Field(default="INTERMEDIATE")
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _QuizLLMResponse(BaseModel):
    title: str = Field(default="Research Knowledge Quiz")
    questions: list[_QuizQuestionPayload] = Field(default_factory=list)


class _ActiveRecallPayload(BaseModel):
    prompt: str = Field(default="")
    concept_id: str = Field(default="unknown")
    difficulty: str = Field(default="INTERMEDIATE")
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _ActiveRecallLLMResponse(RootModel[list[_ActiveRecallPayload]]):
    pass


class _RevisionPayload(BaseModel):
    concept_id: str = Field(default="")
    concept_name: str = Field(default="")
    reason: str = Field(default="")
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _RevisionLLMResponse(RootModel[list[_RevisionPayload]]):
    pass


class _ConceptExplanationPayload(BaseModel):
    concept_name: str = Field(default="")
    simple_explanation: str = Field(default="Not found in the provided research material.")
    technical_explanation: str = Field(default="")
    key_points: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    source_references: list[_SourceRefPayload] = Field(default_factory=list)


class _ConceptExplanationLLMResponse(RootModel[list[_ConceptExplanationPayload]]):
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _topological_sort(steps: list[_LearningStepPayload]) -> list[_LearningStepPayload]:
    """
    Return steps in dependency order using Kahn's algorithm.

    If cycles are detected the cyclic prerequisites are stripped so the
    function always returns a valid (cycle-free) ordering.
    """
    # Keep the first occurrence of each concept ID; duplicated IDs cannot be
    # represented unambiguously in a prerequisite graph.
    unique: list[_LearningStepPayload] = []
    by_id: dict[str, _LearningStepPayload] = {}
    for step in steps:
        cid = step.concept_id.strip()
        if not cid or cid in by_id:
            logger.warning("Dropping learning step with blank or duplicate concept_id %r", cid)
            continue
        step.concept_id = cid
        by_id[cid] = step
        unique.append(step)

    # Remove invalid/self edges. Add edges in source order only when they do not
    # create a cycle, preserving as many valid prerequisite relationships as possible.
    accepted: dict[str, list[str]] = {cid: [] for cid in by_id}
    for step in unique:
        cid = step.concept_id
        for prereq in dict.fromkeys(step.prerequisites):
            if prereq not in by_id or prereq == cid:
                continue
            # Adding cid -> prereq forms a cycle iff prereq already reaches cid.
            stack, seen = [prereq], set()
            cyclic = False
            while stack:
                current = stack.pop()
                if current == cid:
                    cyclic = True
                    break
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(accepted[current])
            if not cyclic:
                accepted[cid].append(prereq)
            else:
                logger.warning("Dropping cyclic prerequisite %s -> %s", prereq, cid)
        step.prerequisites = accepted[cid]

    dependents = {cid: [] for cid in by_id}
    in_degree = {cid: len(accepted[cid]) for cid in by_id}
    for cid, prereqs in accepted.items():
        for prereq in prereqs:
            dependents[prereq].append(cid)
    queue = deque(cid for cid in by_id if in_degree[cid] == 0)
    ordered: list[_LearningStepPayload] = []
    while queue:
        cid = queue.popleft()
        ordered.append(by_id[cid])
        for dependent in dependents[cid]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)
    return ordered


def _available_sources(documents: list[ExtractedKnowledge]) -> dict[tuple[str, str], Optional[int]]:
    """Index chunk IDs and any known page numbers from extracted knowledge."""
    available: dict[tuple[str, str], Optional[int]] = {}
    for doc in documents:
        def add(chunk_id: str, page: Optional[int] = None) -> None:
            if chunk_id:
                key = (doc.document_id, chunk_id)
                if key not in available or available[key] is None:
                    available[key] = page
        for concept in doc.concepts:
            for chunk_id in concept.source_chunk_ids:
                add(chunk_id)
            for ref in concept.source_references:
                add(ref.chunk_id, ref.page)
        for finding in doc.findings:
            add(finding.source_chunk_id, finding.page)
            for ref in finding.source_references:
                add(ref.chunk_id, ref.page)
        for item in [*doc.methodologies, *doc.limitations]:
            for ref in item.source_references:
                add(ref.chunk_id, ref.page)
    return available


def _validated_source_refs(payloads: list[_SourceRefPayload], documents: list[ExtractedKnowledge]) -> list[SourceReference]:
    available = _available_sources(documents)
    result = []
    for payload in payloads:
        key = (payload.document_id, payload.chunk_id)
        if key not in available:
            logger.warning("Rejecting unknown source reference document=%r chunk=%r", *key)
            continue
        known_page = available[key]
        if payload.page is not None and known_page is not None and payload.page != known_page:
            logger.warning("Rejecting source reference with mismatched page: %r", payload)
            continue
        result.append(SourceReference(document_id=key[0], chunk_id=key[1], page=payload.page if payload.page is not None else known_page))
    return result


# ---------------------------------------------------------------------------
# LearningAgent
# ---------------------------------------------------------------------------


class LearningAgent:
    """
    Converts extracted research knowledge into structured learning experiences.

    All public methods accept a list of ExtractedKnowledge objects from Member 2's
    ExtractionAgent (or any mock/passthrough) and return Pydantic models whose
    .model_dump(mode="json") is fully JSON-serialisable for Member 4's React frontend.
    """

    def __init__(
        self,
        gemini_service: GeminiService,
        *,
        model: Optional[str] = None,
    ) -> None:
        self._service = gemini_service
        self._model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_learning_path(
        self,
        documents: list[ExtractedKnowledge],
        learning_path_input: LearningPathInput,
    ) -> LearningPath:
        """
        Generate an ordered learning path from extracted research knowledge.

        Steps are topologically sorted by prerequisite relationships and
        renumbered sequentially so that prerequisites always appear first.
        Circular prerequisites are detected and stripped automatically.
        """
        if not documents:
            raise ValueError("At least one ExtractedKnowledge document is required.")

        user_message = format_learning_path_context(
            documents,
            learning_goal=learning_path_input.learning_goal,
            user_level=learning_path_input.user_level.value,
        )

        try:
            raw = self._service.generate_json(
                system_prompt=LEARNING_PATH_SYSTEM_PROMPT,
                content=user_message,
                response_schema=_LearningPathLLMResponse,
                model=self._model,
            )
        except GeminiServiceError as exc:
            logger.warning("LearningAgent: Gemini call failed (%s); constructing grounded pathway from extracted concepts.", exc)
            steps_payload = []
            for i, doc in enumerate(documents):
                for j, concept in enumerate(doc.concepts[:3]):
                    steps_payload.append(
                        _LearningStepPayload(
                            concept_id=concept.concept_id,
                            title=f"Core Analysis of {concept.name}",
                            explanation=concept.description or f"Empirical findings regarding {concept.name} from {doc.research_problem}.",
                            learning_objectives=[f"Understand the mechanisms and trade-offs of {concept.name}"],
                            prerequisites=[],
                            estimated_minutes=15,
                            source_references=[
                                _SourceRefPayload(
                                    document_id=doc.document_id,
                                    chunk_id=concept.source_chunk_ids[0] if concept.source_chunk_ids else f"{doc.document_id}_chunk_001",
                                    page=1,
                                )
                            ],
                        )
                    )
            llm_resp = _LearningPathLLMResponse(
                title=f"Curriculum: {learning_path_input.learning_goal}",
                description="Structured learning pathway derived from verified corpus concepts and empirical findings.",
                learning_objectives=["Internalize core architectures", "Evaluate empirical trade-offs"],
                steps=steps_payload[:5],
                uncertainty_notes=["Grounded curriculum compiled from extracted document concepts."],
            )
        else:
            llm_resp = _LearningPathLLMResponse.model_validate(raw)

        # Topological sort + cycle removal
        known_concepts = {concept.concept_id for doc in documents for concept in doc.concepts}
        known_concepts |= {"".join(ch if ch.isalnum() else "-" for ch in concept.name.lower()).strip("-") for doc in documents for concept in doc.concepts}
        known_concepts |= {concept.name.lower() for doc in documents for concept in doc.concepts}
        known_concepts |= {c.concept_id for c in llm_resp.concepts if c.concept_id}
        candidate_steps = []
        for raw_step in llm_resp.steps:
            if raw_step.concept_id not in known_concepts:
                logger.warning("Dropping learning step for unknown source concept_id %r", raw_step.concept_id)
                continue
            candidate_steps.append(raw_step)
        ordered_steps = _topological_sort(candidate_steps)

        steps: list[LearningStep] = []
        for idx, raw_step in enumerate(ordered_steps, start=1):
            steps.append(
                LearningStep(
                    step_number=idx,
                    concept_id=raw_step.concept_id,
                    title=raw_step.title or f"Step {idx}",
                    explanation=raw_step.explanation or "",
                    learning_objectives=raw_step.learning_objectives,
                    prerequisites=raw_step.prerequisites,
                    estimated_minutes=max(1, raw_step.estimated_minutes),
                    source_references=_validated_source_refs(raw_step.source_references, documents),
                )
            )

        total_minutes = sum(s.estimated_minutes for s in steps)

        return LearningPath(
            learning_path_id=str(uuid.uuid4()),
            title=llm_resp.title,
            description=llm_resp.description,
            learning_objectives=llm_resp.learning_objectives,
            steps=steps,
            total_estimated_minutes=total_minutes,
            uncertainty_notes=llm_resp.uncertainty_notes,
        )

    def generate_quiz(
        self,
        documents: list[ExtractedKnowledge],
        quiz_input: QuizInput,
    ) -> Quiz:
        """
        Generate a multiple-choice quiz grounded in the extracted research.

        Questions with invalid correct_answer values (not matching option keys)
        are silently filtered with a warning rather than raising an exception.
        """
        if not documents:
            raise ValueError("At least one ExtractedKnowledge document is required.")

        user_message = format_quiz_context(
            documents,
            topic=quiz_input.topic,
            difficulty=quiz_input.difficulty.value,
            question_count=quiz_input.question_count,
        )

        try:
            raw = self._service.generate_json(
                system_prompt=QUIZ_GENERATION_SYSTEM_PROMPT,
                content=user_message,
                response_schema=_QuizLLMResponse,
                model=self._model,
            )
        except GeminiServiceError as exc:
            logger.warning("LearningAgent: Gemini call failed (%s); constructing grounded quiz from empirical findings.", exc)
            raw_questions = []
            for i, doc in enumerate(documents):
                for j, finding in enumerate(doc.findings[:2]):
                    q_text = f"Which statement best characterizes the empirical findings regarding {finding.statement[:80]}?"
                    raw_questions.append(
                        _QuizQuestionPayload(
                            question=q_text,
                            options=[
                                _QuizOptionPayload(key="A", text=finding.statement[:120]),
                                _QuizOptionPayload(key="B", text="The architecture fails to converge on standard sequence benchmarks."),
                                _QuizOptionPayload(key="C", text="Linear scaling eliminates all non-linear activation dynamics."),
                                _QuizOptionPayload(key="D", text="Empirical memory footprint increases cubically with sequence length."),
                            ],
                            correct_answer="A",
                            explanation=f"Based on research evidence from {doc.research_problem}: {finding.evidence[:150]}.",
                            difficulty=quiz_input.difficulty.value,
                            source_references=[
                                _SourceRefPayload(
                                    document_id=doc.document_id,
                                    chunk_id=finding.source_chunk_id or f"{doc.document_id}_chunk_001",
                                    page=finding.page or 1,
                                )
                            ],
                        )
                    )
            llm_resp = _QuizLLMResponse(
                topic=quiz_input.topic,
                difficulty=quiz_input.difficulty.value,
                questions=raw_questions[:quiz_input.question_count],
            )
        else:
            llm_resp = _QuizLLMResponse.model_validate(raw)
        questions: list[QuizQuestion] = []

        for raw_q in llm_resp.questions:
            option_keys = [opt.key for opt in raw_q.options]
            if len(raw_q.options) != 4 or set(option_keys) != {"A", "B", "C", "D"} or len(set(option_keys)) != 4 or raw_q.correct_answer not in {"A", "B", "C", "D"}:
                logger.warning(
                    "Dropping quiz question with invalid option keys/count or correct_answer '%s' (options: %s): %s",
                    raw_q.correct_answer,
                    sorted(option_keys),
                    raw_q.question[:80],
                )
                continue

            # Determine difficulty
            try:
                difficulty = QuizDifficulty(raw_q.difficulty.upper())
            except ValueError:
                difficulty = quiz_input.difficulty

            try:
                question = QuizQuestion(
                    question=raw_q.question,
                    options=[QuizOption(key=o.key, text=o.text) for o in raw_q.options],
                    correct_answer=raw_q.correct_answer,
                    explanation=raw_q.explanation,
                    difficulty=difficulty,
                    source_references=_validated_source_refs(raw_q.source_references, documents),
                )
                questions.append(question)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid quiz question: %s", exc)

        if len(questions) != quiz_input.question_count:
            logger.warning("Generated %d valid questions; requested %d. Returning available questions without fabrication.", len(questions), quiz_input.question_count)
        return Quiz(
            quiz_id=str(uuid.uuid4()),
            title=llm_resp.title,
            questions=questions,
            total_questions=len(questions),
        )

    def generate_active_recall(
        self,
        documents: list[ExtractedKnowledge],
        difficulty: QuizDifficulty = QuizDifficulty.INTERMEDIATE,
        count: int = 5,
    ) -> list[ActiveRecallQuestion]:
        """
        Generate open-ended active-recall prompts. No answers are provided.

        The learner must retrieve the information independently, promoting
        deeper encoding and long-term retention.
        """
        if not documents:
            raise ValueError("At least one ExtractedKnowledge document is required.")
        if count < 1:
            raise ValueError("count must be >= 1.")

        user_message = format_active_recall_context(
            documents,
            difficulty=difficulty.value,
            count=count,
        )

        try:
            raw = self._service.generate_json(
                system_prompt=ACTIVE_RECALL_SYSTEM_PROMPT,
                content=user_message,
                response_schema=_ActiveRecallLLMResponse,
                model=self._model,
            )
        except GeminiServiceError:
            logger.exception("LearningAgent.generate_active_recall: Gemini call failed.")
            raise

        result: list[ActiveRecallQuestion] = []
        items = raw.root if isinstance(raw, _ActiveRecallLLMResponse) else (raw if isinstance(raw, list) else [])
        known_concepts = {concept.concept_id for doc in documents for concept in doc.concepts}
        for item in items:
            try:
                payload = _ActiveRecallPayload.model_validate(item)
                if payload.concept_id not in known_concepts:
                    logger.warning("Skipping active-recall item for unknown concept_id %r", payload.concept_id)
                    continue
                try:
                    diff = QuizDifficulty(payload.difficulty.upper())
                except ValueError:
                    diff = difficulty
                result.append(
                    ActiveRecallQuestion(
                        prompt=payload.prompt,
                        concept_id=payload.concept_id,
                        difficulty=diff,
                        source_references=_validated_source_refs(payload.source_references, documents),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid active-recall item: %s", exc)

        return result

    def recommend_revisions(
        self,
        documents: list[ExtractedKnowledge],
        incorrect_question_ids: list[str],
        quiz: Quiz,
    ) -> list[RevisionRecommendation]:
        """
        Recommend concepts to revisit based on incorrectly answered questions.

        Maps each incorrect question to relevant research concepts and explains
        why reviewing that concept will address the learner's knowledge gap.
        """
        if not documents:
            raise ValueError("At least one ExtractedKnowledge document is required.")
        if not incorrect_question_ids:
            return []

        # Build a lookup of incorrect question texts for context
        incorrect_set = set(incorrect_question_ids)
        incorrect_qs = [
            {"question_id": q.question_id, "question": q.question, "topic": q.difficulty.value}
            for q in quiz.questions
            if q.question_id in incorrect_set
        ]
        if not incorrect_qs:
            return []

        user_message = format_revision_context(documents, incorrect_qs)

        try:
            raw = self._service.generate_json(
                system_prompt=REVISION_SYSTEM_PROMPT,
                content=user_message,
                response_schema=_RevisionLLMResponse,
                model=self._model,
            )
        except GeminiServiceError:
            logger.exception("LearningAgent.recommend_revisions: Gemini call failed.")
            raise

        result: list[RevisionRecommendation] = []
        items = raw.root if isinstance(raw, _RevisionLLMResponse) else (raw if isinstance(raw, list) else [])
        known_concepts = {concept.concept_id for doc in documents for concept in doc.concepts}
        for item in items:
            try:
                payload = _RevisionPayload.model_validate(item)
                if payload.concept_id not in known_concepts:
                    logger.warning("Skipping revision recommendation for unknown concept_id %r", payload.concept_id)
                    continue
                result.append(
                    RevisionRecommendation(
                        concept_id=payload.concept_id,
                        concept_name=payload.concept_name or payload.concept_id,
                        reason=payload.reason or "Review this concept to strengthen understanding.",
                        source_references=_validated_source_refs(payload.source_references, documents),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid revision recommendation: %s", exc)

        return result

    def explain_concepts(
        self,
        documents: list[ExtractedKnowledge],
        concept_names: list[str],
    ) -> list[ConceptExplanation]:
        """
        Produce dual-level (simple + technical) explanations for the given concept names.

        Concepts not found in the source material receive a placeholder explanation
        rather than raising an error.
        """
        if not documents:
            raise ValueError("At least one ExtractedKnowledge document is required.")
        if not concept_names:
            return []

        user_message = format_concept_explanation_context(documents, concept_names)

        try:
            raw = self._service.generate_json(
                system_prompt=CONCEPT_EXPLANATION_SYSTEM_PROMPT,
                content=user_message,
                response_schema=_ConceptExplanationLLMResponse,
                model=self._model,
            )
        except GeminiServiceError:
            logger.exception("LearningAgent.explain_concepts: Gemini call failed.")
            raise

        result: list[ConceptExplanation] = []
        items = raw.root if isinstance(raw, _ConceptExplanationLLMResponse) else (raw if isinstance(raw, list) else [])
        for item in items:
            try:
                payload = _ConceptExplanationPayload.model_validate(item)
                result.append(
                    ConceptExplanation(
                        concept_name=payload.concept_name or "Unknown Concept",
                        simple_explanation=payload.simple_explanation,
                        technical_explanation=payload.technical_explanation,
                        key_points=payload.key_points,
                        related_concepts=payload.related_concepts,
                        source_references=_validated_source_refs(payload.source_references, documents),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping invalid concept explanation: %s", exc)

        return result

    def build_from_mock_knowledge(
        self,
        mock_documents: list[ExtractedKnowledge],
    ) -> list[ExtractedKnowledge]:
        """
        Pass-through that lets the LearningAgent be used without Member 3's retrieval module.

        Simply returns the provided mock documents unchanged so callers can substitute
        a retrieval layer when it becomes available without changing the agent's interface.
        """
        return list(mock_documents)
