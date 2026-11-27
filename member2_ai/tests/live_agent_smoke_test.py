"""Sequential, real-Gemini smoke checks for Member 2 agents.

Run from the repository root with ``python member2_ai/tests/live_agent_smoke_test.py``.
This is intentionally not part of pytest: it consumes live API quota.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from pydantic import BaseModel

from member2_ai.agents.decision_agent import DecisionInput, DecisionSupportAgent
from member2_ai.agents.gap_analysis_agent import GapAnalysisAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.knowledge_graph_agent import KnowledgeGraphAgent
from member2_ai.agents.learning_agent import (
    LearningAgent,
    LearningPathInput,
    QuizDifficulty,
    QuizInput,
    UserLevel,
)
from member2_ai.agents.schemas import (
    Concept,
    ExtractedKnowledge,
    Finding,
    Limitation,
    Methodology,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.agents.synthesis_agent import SynthesisAgent


def sample_documents() -> list[ExtractedKnowledge]:
    """Two compact studies with real-looking, internally consistent citations."""
    return [
        ExtractedKnowledge(
            document_id="smoke-study-a",
            research_topic="Retrieval practice in undergraduate biology",
            research_problem="Whether spaced retrieval improves delayed recall.",
            objectives=["Compare spaced retrieval with rereading."],
            concepts=[
                Concept(
                    concept_id="spaced-retrieval",
                    name="Spaced retrieval",
                    description="Practice recalling material across separated sessions.",
                    source_references=[SourceReference(document_id="smoke-study-a", chunk_id="a-c1", page=1)],
                ),
                Concept(
                    concept_id="active-recall",
                    name="Active recall",
                    description="Attempting to retrieve information from memory.",
                    source_references=[SourceReference(document_id="smoke-study-a", chunk_id="a-c1", page=1)],
                ),
            ],
            findings=[
                Finding(
                    finding_id="a-f1",
                    statement="The spaced retrieval group scored higher on a delayed test than the rereading group.",
                    evidence="Delayed recall was 18% higher after seven days.",
                    source_references=[SourceReference(document_id="smoke-study-a", chunk_id="a-c2", page=2)],
                )
            ],
            methodologies=[
                Methodology(
                    name="Controlled classroom trial",
                    description="Students were assigned to spaced retrieval or rereading conditions.",
                    source_references=[SourceReference(document_id="smoke-study-a", chunk_id="a-c1", page=1)],
                )
            ],
            limitations=[
                Limitation(
                    description="Follow-up lasted only seven days.",
                    source_references=[SourceReference(document_id="smoke-study-a", chunk_id="a-c3", page=4)],
                )
            ],
        ),
        ExtractedKnowledge(
            document_id="smoke-study-b",
            research_topic="Retrieval practice in introductory physics",
            research_problem="Whether retrieval practice benefits novice learners without added scaffolding.",
            objectives=["Evaluate retrieval practice in a novice classroom."],
            concepts=[
                Concept(
                    concept_id="spaced-retrieval",
                    name="Spaced retrieval",
                    description="Practice recalling material across separated sessions.",
                    source_references=[SourceReference(document_id="smoke-study-b", chunk_id="b-c1", page=1)],
                ),
                Concept(
                    concept_id="active-recall",
                    name="Active recall",
                    description="Attempting to retrieve information from memory.",
                    source_references=[SourceReference(document_id="smoke-study-b", chunk_id="b-c1", page=1)],
                ),
            ],
            findings=[
                Finding(
                    finding_id="b-f1",
                    statement="Retrieval practice showed little advantage for novice learners without scaffolding.",
                    evidence="The unscaffolded group had no clear improvement over review exercises.",
                    source_references=[SourceReference(document_id="smoke-study-b", chunk_id="b-c2", page=3)],
                )
            ],
            methodologies=[
                Methodology(
                    name="Classroom comparison study",
                    description="Novice learners completed retrieval exercises with or without scaffolding.",
                    source_references=[SourceReference(document_id="smoke-study-b", chunk_id="b-c1", page=1)],
                )
            ],
            limitations=[
                Limitation(
                    description="The study used a small single-course cohort.",
                    source_references=[SourceReference(document_id="smoke-study-b", chunk_id="b-c3", page=5)],
                )
            ],
        ),
    ]


def source_index(documents: list[ExtractedKnowledge]) -> tuple[set[str], set[tuple[str, str]], dict[tuple[str, str], int | None]]:
    doc_ids: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    pages: dict[tuple[str, str], int | None] = {}
    for doc in documents:
        doc_ids.add(doc.document_id)

        def add(ref: SourceReference) -> None:
            pair = (ref.document_id, ref.chunk_id)
            pairs.add(pair)
            pages[pair] = ref.page

        for concept in doc.concepts:
            for ref in concept.source_references:
                add(ref)
            for chunk_id in concept.source_chunk_ids:
                pairs.add((doc.document_id, chunk_id))
        for finding in doc.findings:
            for ref in finding.source_references:
                add(ref)
        for item in [*doc.methodologies, *doc.limitations]:
            for ref in item.source_references:
                add(ref)
    return doc_ids, pairs, pages


def validate_citations(value: Any, doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> int:
    """Walk output models and validate citation-like document/chunk/page fields."""
    seen: set[int] = set()
    count = 0

    def walk(item: Any) -> None:
        nonlocal count
        if isinstance(item, BaseModel):
            if id(item) in seen:
                return
            seen.add(id(item))
            fields = item.model_dump()
            doc_id = fields.get("document_id")
            chunk_id = fields.get("chunk_id")
            if isinstance(doc_id, str) and isinstance(chunk_id, str):
                pair = (doc_id, chunk_id)
                if doc_id not in doc_ids or pair not in pairs:
                    raise AssertionError(f"Unrecognized source reference {doc_id}/{chunk_id}")
                page = fields.get("page")
                known_page = pages.get(pair)
                if page is not None and known_page is not None and page != known_page:
                    raise AssertionError(f"Invalid page {page} for source reference {doc_id}/{chunk_id}")
                count += 1
            for field_value in item.__dict__.values():
                walk(field_value)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                walk(child)
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)

    walk(value)
    return count


def require_nonempty_output(output: BaseModel, required_fields: tuple[str, ...]) -> None:
    for name in required_fields:
        value = getattr(output, name)
        if not value:
            raise AssertionError(f"Expected nonempty {name}")


def test_synthesis(service: GeminiService, docs: list[ExtractedKnowledge], doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> None:
    result = SynthesisAgent(service).synthesize(docs)
    if not isinstance(result, ResearchSynthesis):
        raise AssertionError(f"Expected ResearchSynthesis, got {type(result).__name__}")
    if set(result.document_ids) != doc_ids:
        raise AssertionError(f"Synthesis document IDs mismatch: {result.document_ids}")
    if result.coverage.failed_batches or result.coverage.omitted_document_ids:
        raise AssertionError("Synthesis reports failed batches or omitted documents")
    if not any((result.common_topics, result.common_findings, result.contradictory_findings,
                result.methodology_comparisons, result.recurring_limitations, result.research_trends)):
        raise AssertionError("Synthesis returned no substantive comparison or trend")
    validate_citations(result, doc_ids, pairs, pages)
    for group in (result.common_topics, result.common_findings, result.contradictory_findings,
                  result.methodology_comparisons, result.recurring_limitations, result.research_trends):
        for item in group:
            if not set(item.supporting_document_ids).issubset(doc_ids):
                raise AssertionError("Synthesis contains an unknown supporting document ID")


def test_graph(service: GeminiService, docs: list[ExtractedKnowledge], doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> None:
    result = KnowledgeGraphAgent(service).build_graph(docs)
    require_nonempty_output(result, ("nodes",))
    llm_failures = [warning for warning in result.warnings if "Gemini relationship inference failed" in warning]
    if llm_failures:
        raise RuntimeError(llm_failures[0])
    for node in result.nodes:
        if not set(node.source_document_ids).issubset(doc_ids):
            raise AssertionError(f"Graph node {node.node_id} references an unknown document")
    for edge in result.edges:
        if not set(edge.source_document_ids).issubset(doc_ids):
            raise AssertionError(f"Graph edge {edge.edge_id} references an unknown document")
        for chunk_id in edge.source_chunk_ids:
            if not any(doc_id in doc_ids and (doc_id, chunk_id) in pairs for doc_id in edge.source_document_ids):
                raise AssertionError(f"Graph edge {edge.edge_id} references an unknown source chunk")
        if edge.page_references:
            known_edge_pages = {pages.get((doc_id, chunk_id)) for doc_id in edge.source_document_ids
                                for chunk_id in edge.source_chunk_ids if (doc_id, chunk_id) in pairs}
            if any(page not in known_edge_pages for page in edge.page_references):
                raise AssertionError(f"Graph edge {edge.edge_id} references an unknown source page")


def test_gap_analysis(service: GeminiService, docs: list[ExtractedKnowledge], doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> None:
    result = GapAnalysisAgent(service).analyze(docs)
    if not result.document_ids or set(result.document_ids) != doc_ids:
        raise AssertionError("Gap analysis returned missing or unexpected document IDs")
    fallback = next((u for u in result.uncertainties if "Gap synthesis LLM call failed" in u), None)
    if fallback:
        raise RuntimeError(fallback)
    require_nonempty_output(result, ("supporting_evidence", "methodological_weaknesses", "potential_research_gaps"))
    validate_citations(result, doc_ids, pairs, pages)
    for item in [*result.supporting_evidence, *result.contradictory_evidence]:
        if item.source_document_id not in doc_ids:
            raise AssertionError(f"Gap evidence {item.evidence_id} references an unknown document")
        if item.source_chunk_id and (item.source_document_id, item.source_chunk_id) not in pairs:
            raise AssertionError(f"Gap evidence {item.evidence_id} references an unknown source chunk")


def test_learning(service: GeminiService, docs: list[ExtractedKnowledge], doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> None:
    agent = LearningAgent(service)
    path = agent.generate_learning_path(
        docs,
        LearningPathInput(
            document_set_id="smoke-learning-set",
            document_ids=sorted(doc_ids),
            learning_goal="Understand when spaced retrieval helps novice learners",
            user_level=UserLevel.INTERMEDIATE,
        ),
    )
    require_nonempty_output(path, ("steps",))
    if [step.step_number for step in path.steps] != list(range(1, len(path.steps) + 1)):
        raise AssertionError("Learning path step numbering is not sequential")
    known_concepts = {concept.concept_id for doc in docs for concept in doc.concepts}
    if any(step.concept_id not in known_concepts for step in path.steps):
        raise AssertionError("Learning path contains an unknown concept ID")
    if validate_citations(path, doc_ids, pairs, pages) == 0:
        raise AssertionError("Learning path returned no verifiable source references")

    quiz = agent.generate_quiz(
        docs,
        QuizInput(
            document_set_id="smoke-learning-set",
            document_ids=sorted(doc_ids),
            topic="Spaced retrieval and delayed recall",
            difficulty=QuizDifficulty.BEGINNER,
            question_count=1,
        ),
    )
    if len(quiz.questions) != 1 or quiz.total_questions != 1:
        raise AssertionError(f"Expected one quiz question, received {len(quiz.questions)}")
    for question in quiz.questions:
        if [option.key for option in question.options] != ["A", "B", "C", "D"]:
            raise AssertionError("Quiz question options are not exactly A, B, C, D")
        if question.correct_answer not in {option.key for option in question.options}:
            raise AssertionError("Quiz correct answer does not match an option")
    if validate_citations(quiz, doc_ids, pairs, pages) == 0:
        raise AssertionError("Quiz returned no verifiable source references")


def test_decision(service: GeminiService, docs: list[ExtractedKnowledge], doc_ids: set[str], pairs: set[tuple[str, str]], pages: dict[tuple[str, str], int | None]) -> None:
    result = DecisionSupportAgent(service).generate_decision_report(
        docs,
        DecisionInput(
            decision_question="Should an introductory course use spaced retrieval as its primary review method?",
            candidate_approaches=["Spaced retrieval with scaffolding", "Rereading and review exercises"],
            context="Choose an approach for novice learners while accounting for delayed recall and implementation limits.",
        ),
    )
    if not isinstance(result.decision_question, str) or not result.decision_question.strip():
        raise AssertionError("Decision report omitted its decision question")
    require_nonempty_output(result, ("research_options", "evidence_assessments", "risks"))
    if result.recommendation is None:
        raise AssertionError("Decision report did not produce an evidence-backed recommendation")
    citation_count = validate_citations(result, doc_ids, pairs, pages)
    if citation_count == 0:
        raise AssertionError("Decision report returned no verifiable citations")
    if not result.recommendation.source_references:
        raise AssertionError("Recommendation has no validated source references")


def sanitized_error(exc: BaseException) -> str:
    message = str(exc).replace("\r", " ").replace("\n", " ")
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", message)
    message = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
    message = re.sub(r"\s+", " ", message).strip()
    if len(message) > 300:
        message = message[:297] + "..."
    return message or "(no error message)"


def main() -> int:
    docs = sample_documents()
    doc_ids, pairs, pages = source_index(docs)
    checks = [
        ("SynthesisAgent", test_synthesis),
        ("KnowledgeGraphAgent", test_graph),
        ("GapAnalysisAgent", test_gap_analysis),
        ("LearningAgent (path + quiz)", test_learning),
        ("DecisionSupportAgent", test_decision),
    ]
    try:
        service = GeminiService()
    except Exception as exc:
        service = None
        service_error = exc
    else:
        service_error = None

    results: list[tuple[str, bool]] = []
    for name, check in checks:
        try:
            if service_error is not None:
                raise service_error
            check(service, docs, doc_ids, pairs, pages)
        except Exception as exc:
            print(f"FAIL {name}: {type(exc).__name__}: {sanitized_error(exc)}")
            results.append((name, False))
        else:
            print(f"PASS {name}")
            results.append((name, True))

    passed = sum(ok for _, ok in results)
    failed = len(results) - passed
    print(f"\nTotal: {passed} PASS, {failed} FAIL")
    print(f"All five agents live-validated: {'YES' if failed == 0 else 'NO'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
