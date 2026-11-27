"""Unit tests for LearningAgent — all using mocked GeminiService (no real API key)."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.learning_agent import (
    ActiveRecallQuestion,
    ConceptExplanation,
    LearningAgent,
    LearningPath,
    LearningPathInput,
    Quiz,
    QuizDifficulty,
    QuizInput,
    QuizQuestion,
    RevisionRecommendation,
    UserLevel,
    _LearningStepPayload,
    _SourceRefPayload,
    _validated_source_refs,
    _topological_sort,
)
from member2_ai.agents.schemas import (
    Concept,
    DocumentChunk,
    ExtractedKnowledge,
    Finding,
    Limitation,
    Methodology,
    SourceReference,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _mock_gemini_service(responses: list[object]) -> tuple[GeminiService, MagicMock]:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = responses
    return (
        GeminiService(
            client=mock_client,
            max_retries=0,
            retry_base_delay=0.0,
            retry_max_delay=0.0,
            load_env=False,
        ),
        mock_client,
    )


def _json_resp(payload: object) -> SimpleNamespace:
    return SimpleNamespace(text=json.dumps(payload))


def _sample_document(doc_id: str = "paper-1") -> ExtractedKnowledge:
    return ExtractedKnowledge(
        document_id=doc_id,
        research_topic="Spaced Retrieval Learning",
        research_problem="How does spaced retrieval affect long-term retention?",
        objectives=["Measure 7-day recall gains.", "Compare quiz vs rereading."],
        concepts=[
            Concept(
                concept_id="spaced-retrieval",
                name="Spaced Retrieval",
                description="Retrieving information across expanding intervals.",
                source_chunk_ids=["c1"],
            ),
            Concept(
                concept_id="active-recall",
                name="Active Recall",
                description="Actively reconstructing information from memory.",
                source_chunk_ids=["c1"],
            ),
        ],
        methodologies=[
            Methodology(
                name="Controlled Quiz Trial",
                description="Randomized study comparing quiz vs rereading.",
                tools_or_datasets=["STEM-Quiz"],
                source_references=[
                    SourceReference(document_id=doc_id, chunk_id="c1", page=2)
                ],
            )
        ],
        findings=[
            Finding(
                finding_id="f-1",
                statement="Spaced retrieval improved 7-day recall by 24%.",
                evidence="Participants who used spaced retrieval showed 24% higher retention.",
                source_document_id=doc_id,
                source_chunk_id="c1",
                page=2,
            )
        ],
        limitations=[
            Limitation(
                description="Short 7-day follow-up window.",
                source_references=[
                    SourceReference(document_id=doc_id, chunk_id="c1", page=2)
                ],
            )
        ],
    )


def _sample_learning_path_response() -> dict:
    return {
        "title": "Mastering Spaced Retrieval",
        "description": "A beginner-friendly path through spaced retrieval research.",
        "learning_objectives": [
            "Explain what spaced retrieval is.",
            "Describe the evidence supporting its effectiveness.",
        ],
        "concepts": [
            {
                "concept_id": "active-recall",
                "concept_name": "Active Recall",
                "simple_explanation": "Testing yourself to remember information.",
                "technical_explanation": "Effortful retrieval of encoded memory traces.",
                "key_points": ["Strengthens memory traces", "More effective than rereading"],
                "related_concepts": ["spaced-retrieval"],
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            },
            {
                "concept_id": "spaced-retrieval",
                "concept_name": "Spaced Retrieval",
                "simple_explanation": "Revisiting material at growing time intervals.",
                "technical_explanation": "Retrieval practice distributed across expanding intervals.",
                "key_points": ["Improves long-term retention", "Beats massed practice"],
                "related_concepts": ["active-recall"],
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            },
        ],
        "steps": [
            {
                "step_number": 1,
                "concept_id": "active-recall",
                "title": "Introduction to Active Recall",
                "explanation": "Learn how testing yourself boosts memory.",
                "learning_objectives": ["Define active recall in your own words."],
                "prerequisites": [],
                "estimated_minutes": 15,
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            },
            {
                "step_number": 2,
                "concept_id": "spaced-retrieval",
                "title": "Understanding Spaced Retrieval",
                "explanation": "Build on active recall to understand spacing effects.",
                "learning_objectives": ["Explain spaced retrieval and its benefits."],
                "prerequisites": ["active-recall"],
                "estimated_minutes": 20,
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            },
        ],
        "uncertainty_notes": [],
    }


def _sample_quiz_response() -> dict:
    return {
        "title": "Spaced Retrieval Quiz",
        "questions": [
            {
                "question": "By how much did spaced retrieval improve 7-day recall?",
                "options": [
                    {"key": "A", "text": "10%"},
                    {"key": "B", "text": "24%"},
                    {"key": "C", "text": "50%"},
                    {"key": "D", "text": "5%"},
                ],
                "correct_answer": "B",
                "explanation": "The paper reports a 24% improvement in 7-day recall.",
                "difficulty": "INTERMEDIATE",
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            }
        ],
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLearningAgent:
    def test_topological_sort_deduplicates_and_prunes_invalid_edges(self) -> None:
        steps = [
            _LearningStepPayload(concept_id="a", prerequisites=["missing", "a"]),
            _LearningStepPayload(concept_id="b", prerequisites=["a"]),
            _LearningStepPayload(concept_id="a", prerequisites=[]),
        ]
        result = _topological_sort(steps)
        assert [step.concept_id for step in result] == ["a", "b"]
        assert result[0].prerequisites == []
        assert result[1].prerequisites == ["a"]

    def test_topological_sort_breaks_cycle_and_keeps_valid_edges(self) -> None:
        steps = [
            _LearningStepPayload(concept_id="a", prerequisites=["b"]),
            _LearningStepPayload(concept_id="b", prerequisites=["a"]),
            _LearningStepPayload(concept_id="c", prerequisites=["b"]),
        ]
        result = _topological_sort(steps)
        positions = {step.concept_id: i for i, step in enumerate(result)}
        assert len(result) == 3
        assert positions["b"] < positions["a"]
        assert positions["b"] < positions["c"]

    def test_citations_reject_unknown_document_chunk_and_wrong_page(self) -> None:
        refs = _validated_source_refs(
            [
                _SourceRefPayload(document_id="other", chunk_id="c1", page=2),
                _SourceRefPayload(document_id="paper-1", chunk_id="missing", page=2),
                _SourceRefPayload(document_id="paper-1", chunk_id="c1", page=99),
                _SourceRefPayload(document_id="paper-1", chunk_id="c1", page=2),
            ],
            [_sample_document()],
        )
        assert [(ref.document_id, ref.chunk_id, ref.page) for ref in refs] == [("paper-1", "c1", 2)]

    def test_learning_path_generation(self) -> None:
        """Valid learning path is returned with steps, objectives, and citations."""
        service, _ = _mock_gemini_service([_json_resp(_sample_learning_path_response())])
        agent = LearningAgent(service)
        docs = [_sample_document()]

        result = agent.generate_learning_path(
            docs,
            LearningPathInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                learning_goal="Understand spaced retrieval.",
                user_level=UserLevel.BEGINNER,
            ),
        )

        assert isinstance(result, LearningPath)
        assert result.title == "Mastering Spaced Retrieval"
        assert len(result.steps) == 2
        assert result.total_estimated_minutes == 35
        assert len(result.learning_objectives) == 2
        # steps should have source_references
        for step in result.steps:
            assert len(step.source_references) > 0
            assert step.source_references[0].document_id == "paper-1"

    def test_concept_ordering_respects_prerequisites(self) -> None:
        """Step with prerequisite always gets a higher step_number than its prerequisite."""
        service, _ = _mock_gemini_service([_json_resp(_sample_learning_path_response())])
        agent = LearningAgent(service)

        result = agent.generate_learning_path(
            [_sample_document()],
            LearningPathInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                learning_goal="Learn spaced retrieval.",
            ),
        )

        # active-recall (no prereqs) must come before spaced-retrieval (prereq: active-recall)
        step_map = {s.concept_id: s.step_number for s in result.steps}
        assert step_map["active-recall"] < step_map["spaced-retrieval"]

    def test_circular_prerequisites_resolved(self) -> None:
        """Circular prerequisite in LLM response is detected and stripped without crash."""
        circular_resp = _sample_learning_path_response()
        # Introduce a cycle: A → B → A
        circular_resp["steps"][0]["prerequisites"] = ["spaced-retrieval"]  # active-recall needs spaced-retrieval
        circular_resp["steps"][1]["prerequisites"] = ["active-recall"]    # spaced-retrieval needs active-recall

        service, _ = _mock_gemini_service([_json_resp(circular_resp)])
        agent = LearningAgent(service)

        result = agent.generate_learning_path(
            [_sample_document()],
            LearningPathInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                learning_goal="Handle cycles gracefully.",
            ),
        )

        # Should complete without raising; step_number ordering must still be valid
        assert isinstance(result, LearningPath)
        assert len(result.steps) == 2
        step_numbers = [s.step_number for s in result.steps]
        assert sorted(step_numbers) == list(range(1, len(result.steps) + 1))

    def test_beginner_learning_path(self) -> None:
        """BEGINNER level is passed through correctly and path is generated successfully."""
        service, mock_client = _mock_gemini_service([_json_resp(_sample_learning_path_response())])
        agent = LearningAgent(service)

        result = agent.generate_learning_path(
            [_sample_document()],
            LearningPathInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                learning_goal="Beginner introduction.",
                user_level=UserLevel.BEGINNER,
            ),
        )

        assert isinstance(result, LearningPath)
        # Verify the user_level was forwarded in the prompt (call arg contains "BEGINNER")
        call_args = mock_client.models.generate_content.call_args
        prompt_text = str(call_args)
        assert "BEGINNER" in prompt_text

    def test_advanced_quiz_generation(self) -> None:
        """ADVANCED difficulty quiz is returned with 4 options per question."""
        service, _ = _mock_gemini_service([_json_resp(_sample_quiz_response())])
        agent = LearningAgent(service)

        result = agent.generate_quiz(
            [_sample_document()],
            QuizInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                topic="Spaced Retrieval",
                difficulty=QuizDifficulty.ADVANCED,
                question_count=1,
            ),
        )

        assert isinstance(result, Quiz)
        assert len(result.questions) == 1
        assert result.total_questions == 1
        q = result.questions[0]
        assert len(q.options) == 4
        option_keys = {o.key for o in q.options}
        assert option_keys == {"A", "B", "C", "D"}

    def test_quiz_correct_answer_validation(self) -> None:
        """Questions with invalid correct_answer are dropped; valid ones are kept."""
        bad_resp = {
            "title": "Test Quiz",
            "questions": [
                {
                    "question": "Valid question.",
                    "options": [
                        {"key": "A", "text": "Op A"},
                        {"key": "B", "text": "Op B"},
                        {"key": "C", "text": "Op C"},
                        {"key": "D", "text": "Op D"},
                    ],
                    "correct_answer": "B",  # valid
                    "explanation": "B is correct.",
                    "difficulty": "BEGINNER",
                    "source_references": [{"document_id": "paper-1", "chunk_id": "c1"}],
                },
                {
                    "question": "Bad question.",
                    "options": [
                        {"key": "A", "text": "Op A"},
                        {"key": "B", "text": "Op B"},
                        {"key": "C", "text": "Op C"},
                        {"key": "D", "text": "Op D"},
                    ],
                    "correct_answer": "Z",  # INVALID
                    "explanation": "Z is not a valid key.",
                    "difficulty": "INTERMEDIATE",
                    "source_references": [],
                },
            ],
        }
        service, _ = _mock_gemini_service([_json_resp(bad_resp)])
        agent = LearningAgent(service)

        result = agent.generate_quiz(
            [_sample_document()],
            QuizInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                topic="Test",
                question_count=2,
            ),
        )

        assert len(result.questions) == 1  # bad question dropped
        assert result.questions[0].correct_answer == "B"
        # Validate the QuizQuestion model itself enforces the constraint
        for q in result.questions:
            assert q.correct_answer in {o.key for o in q.options}

    @pytest.mark.parametrize("keys,answer", [
        (["A", "A", "C", "D"], "A"),
        (["A", "B", "C"], "A"),
        (["A", "B", "C", "D"], "Z"),
    ])
    def test_quiz_rejects_invalid_option_sets(self, keys: list[str], answer: str) -> None:
        response = {"questions": [{"question": "Q?", "options": [{"key": key, "text": "x"} for key in keys], "correct_answer": answer}]}
        service, _ = _mock_gemini_service([_json_resp(response)])
        result = LearningAgent(service).generate_quiz(
            [_sample_document()], QuizInput(document_set_id="ds", topic="T", question_count=2)
        )
        assert result.questions == []
        assert result.total_questions == 0

    def test_quiz_returns_insufficient_valid_questions_without_filling(self) -> None:
        service, _ = _mock_gemini_service([_json_resp(_sample_quiz_response())])
        result = LearningAgent(service).generate_quiz(
            [_sample_document()], QuizInput(document_set_id="ds", topic="T", question_count=3)
        )
        assert len(result.questions) == 1
        assert result.total_questions == 1

    def test_active_recall_generation(self) -> None:
        """Active-recall prompts are returned with no answer field exposed."""
        active_resp = [
            {
                "prompt": "In your own words, what is spaced retrieval and why is it effective?",
                "concept_id": "spaced-retrieval",
                "difficulty": "INTERMEDIATE",
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            }
        ]
        service, _ = _mock_gemini_service([_json_resp(active_resp)])
        agent = LearningAgent(service)

        result = agent.generate_active_recall(
            [_sample_document()],
            difficulty=QuizDifficulty.INTERMEDIATE,
            count=1,
        )

        assert isinstance(result, list)
        assert len(result) == 1
        q = result[0]
        assert isinstance(q, ActiveRecallQuestion)
        assert q.prompt  # non-empty
        assert not hasattr(q, "answer"), "ActiveRecallQuestion must not expose an answer field"
        assert q.concept_id == "spaced-retrieval"
        assert q.source_references[0].document_id == "paper-1"

    def test_citation_preservation(self) -> None:
        """Steps and quiz questions carry source_references with document_id and chunk_id."""
        service_lp, _ = _mock_gemini_service([_json_resp(_sample_learning_path_response())])
        agent_lp = LearningAgent(service_lp)
        lp = agent_lp.generate_learning_path(
            [_sample_document()],
            LearningPathInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                learning_goal="Citations test.",
            ),
        )
        for step in lp.steps:
            for ref in step.source_references:
                assert isinstance(ref, SourceReference)
                assert ref.document_id
                assert ref.chunk_id

        service_q, _ = _mock_gemini_service([_json_resp(_sample_quiz_response())])
        agent_q = LearningAgent(service_q)
        quiz = agent_q.generate_quiz(
            [_sample_document()],
            QuizInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                topic="Spaced Retrieval",
                question_count=1,
            ),
        )
        for q in quiz.questions:
            for ref in q.source_references:
                assert isinstance(ref, SourceReference)
                assert ref.document_id

    def test_empty_input_handling(self) -> None:
        """Empty document list raises ValueError for all generation methods."""
        service, mock_client = _mock_gemini_service([])
        agent = LearningAgent(service)

        with pytest.raises(ValueError, match="ExtractedKnowledge"):
            agent.generate_learning_path(
                [],
                LearningPathInput(
                    document_set_id="ds-1",
                    document_ids=[],
                    learning_goal="Empty test.",
                ),
            )

        with pytest.raises(ValueError, match="ExtractedKnowledge"):
            agent.generate_quiz(
                [],
                QuizInput(
                    document_set_id="ds-1",
                    document_ids=[],
                    topic="Empty",
                    question_count=1,
                ),
            )

        with pytest.raises(ValueError, match="ExtractedKnowledge"):
            agent.generate_active_recall([])

        # No Gemini calls made for empty input
        mock_client.models.generate_content.assert_not_called()

    def test_revision_recommendations(self) -> None:
        """Incorrect question IDs are mapped to concepts the learner should revisit."""
        revision_resp = [
            {
                "concept_id": "spaced-retrieval",
                "concept_name": "Spaced Retrieval",
                "reason": "The question tested the retention percentage, which is covered here.",
                "source_references": [{"document_id": "paper-1", "chunk_id": "c1", "page": 2}],
            }
        ]

        # First build a quiz so we have real question_ids
        service_q, _ = _mock_gemini_service([_json_resp(_sample_quiz_response())])
        agent_q = LearningAgent(service_q)
        quiz = agent_q.generate_quiz(
            [_sample_document()],
            QuizInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                topic="Spaced Retrieval",
                question_count=1,
            ),
        )

        incorrect_ids = [quiz.questions[0].question_id]

        service_r, _ = _mock_gemini_service([_json_resp(revision_resp)])
        agent_r = LearningAgent(service_r)
        recs = agent_r.recommend_revisions(
            [_sample_document()],
            incorrect_question_ids=incorrect_ids,
            quiz=quiz,
        )

        assert isinstance(recs, list)
        assert len(recs) == 1
        rec = recs[0]
        assert isinstance(rec, RevisionRecommendation)
        assert rec.concept_id == "spaced-retrieval"
        assert rec.reason
        assert rec.source_references[0].document_id == "paper-1"

    def test_build_from_mock_knowledge_passthrough(self) -> None:
        """build_from_mock_knowledge returns the same documents unchanged."""
        service, _ = _mock_gemini_service([])
        agent = LearningAgent(service)
        docs = [_sample_document("paper-1"), _sample_document("paper-2")]

        result = agent.build_from_mock_knowledge(docs)

        assert result == docs
        assert result is not docs  # returns a new list

    def test_quiz_model_dump_is_json_serialisable(self) -> None:
        """Quiz output is fully JSON-serialisable via model_dump(mode='json')."""
        import json as _json

        service, _ = _mock_gemini_service([_json_resp(_sample_quiz_response())])
        agent = LearningAgent(service)
        quiz = agent.generate_quiz(
            [_sample_document()],
            QuizInput(
                document_set_id="ds-1",
                document_ids=["paper-1"],
                topic="Spaced Retrieval",
                question_count=1,
            ),
        )

        payload = quiz.model_dump(mode="json")
        serialised = _json.dumps(payload)
        assert '"quiz_id"' in serialised
        assert '"questions"' in serialised
