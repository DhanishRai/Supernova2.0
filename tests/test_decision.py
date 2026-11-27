"""Tests for evidence-grounded research decision support."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.decision_agent import DecisionInput, DecisionReport, DecisionSupportAgent
from agents.gemini_service import GeminiMalformedResponseError, GeminiService
from agents.schemas import ExtractedKnowledge, Finding, Limitation, Methodology, SourceReference


def _service(payload: object) -> tuple[GeminiService, MagicMock]:
    client = MagicMock()
    client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(payload))
    return GeminiService(client=client, max_retries=0, load_env=False), client


def _documents() -> list[ExtractedKnowledge]:
    return [
        ExtractedKnowledge(
            document_id="study-a", research_topic="Retention", research_problem="Choose an intervention.",
            methodologies=[Methodology(name="Spaced quizzes", description="Randomized trial.", source_references=[SourceReference(document_id="study-a", chunk_id="a-1", page=2)])],
            findings=[Finding(finding_id="a-f1", statement="Quizzes improved recall.", evidence="Recall rose 20%.", source_document_id="study-a", source_chunk_id="a-1", page=2)],
            limitations=[Limitation(description="Short follow-up.", source_references=[SourceReference(document_id="study-a", chunk_id="a-2", page=3)])],
        ),
        ExtractedKnowledge(
            document_id="study-b", research_topic="Retention", research_problem="Choose an intervention.",
            methodologies=[Methodology(name="Concept maps", description="Observational classroom study.", source_references=[SourceReference(document_id="study-b", chunk_id="b-1", page=4)])],
            findings=[Finding(finding_id="b-f1", statement="Unscaffolded maps reduced recall.", evidence="Recall fell 8%.", source_document_id="study-b", source_chunk_id="b-1", page=4)],
        ),
    ]


def _response() -> dict:
    return {
        "summary": "Evidence favors spaced quizzes in the supplied studies.",
        "research_options": [
            {"approach": "Spaced quizzes", "methodology": "Randomized trial", "advantages": ["Improved recall"], "disadvantages": ["Short follow-up"], "reported_outcomes": ["Recall rose 20%"], "experimental_conditions": ["Randomized"], "source_references": [{"document_id": "study-a", "chunk_id": "a-1", "page": 2}], "confidence": 0.75, "uncertainty": "Long-term retention is unknown."},
            {"approach": "Concept maps", "methodology": "Observational classroom study", "advantages": [], "disadvantages": ["May reduce recall without scaffolding"], "reported_outcomes": ["Recall fell 8%"], "experimental_conditions": ["Unscaffolded classroom"], "source_references": [{"document_id": "study-b", "chunk_id": "b-1", "page": 4}], "confidence": 0.6},
        ],
        "evidence_assessments": [{"claim": "Spaced quizzes improve recall", "strength": "moderate", "rationale": "One randomized study reports improvement.", "missing_or_weak_evidence": ["Longer follow-up"], "study_limitations": ["Short follow-up"], "source_references": [{"document_id": "study-a", "chunk_id": "a-1", "page": 2}], "confidence": 0.7}],
        "contradictory_findings": [{"claim": "Active interventions have consistent effects", "strength": "mixed", "rationale": "Different approaches produced different outcomes.", "contradictory_findings": ["Quizzes improved recall; unscaffolded maps reduced it."], "source_references": [{"document_id": "study-a", "chunk_id": "a-1", "page": 2}, {"document_id": "study-b", "chunk_id": "b-1", "page": 4}], "confidence": 0.65}],
        "risks": [{"risk": "Short follow-up may overstate durable benefit.", "impact": "Long-term retention may differ.", "likelihood": "medium", "source_references": [{"document_id": "study-a", "chunk_id": "a-2", "page": 3}]}],
        "recommendation": {"direction": "Pilot spaced quizzes with a longer follow-up.", "reasoning": "They have the clearest positive result in the supplied evidence.", "trade_offs": ["Requires repeated learner sessions."], "additional_evidence_needed": ["Delayed retention measurement"], "source_references": [{"document_id": "study-a", "chunk_id": "a-1", "page": 2}], "confidence": 0.72, "uncertainty": "Only one relevant trial is supplied."},
        "confidence": 0.7,
        "uncertainty_notes": ["Evidence comes from a small supplied set."],
    }


class TestDecisionSupportAgent:
    def test_compares_multiple_approaches_and_conditions(self) -> None:
        service, _ = _service(_response())
        report = DecisionSupportAgent(service).generate_decision_report(
            _documents(), DecisionInput(decision_question="Which intervention should be piloted?", candidate_approaches=["Spaced quizzes", "Concept maps"])
        )
        assert isinstance(report, DecisionReport)
        assert {option.approach for option in report.research_options} == {"Spaced quizzes", "Concept maps"}
        assert report.research_options[0].experimental_conditions
        assert report.research_options[0].reported_outcomes

    def test_assesses_strength_contradictions_and_risks(self) -> None:
        service, _ = _service(_response())
        report = DecisionSupportAgent(service).generate_decision_report(_documents(), DecisionInput(decision_question="Which intervention?"))
        assert report.evidence_assessments[0].strength == "moderate"
        assert report.contradictory_findings[0].source_references[1].document_id == "study-b"
        assert report.risks[0].risk.startswith("Short follow-up")

    def test_recommendation_has_tradeoffs_and_valid_sources(self) -> None:
        service, _ = _service(_response())
        report = DecisionSupportAgent(service).generate_decision_report(_documents(), DecisionInput(decision_question="Which intervention?"))
        assert report.recommendation is not None
        assert report.recommendation.trade_offs
        assert report.recommendation.additional_evidence_needed
        assert report.recommendation.source_references[0].chunk_id == "a-1"

    def test_invalid_citations_are_removed_and_uncited_recommendation_omitted(self) -> None:
        payload = _response()
        payload["recommendation"]["source_references"] = [{"document_id": "fake-doc", "chunk_id": "invented"}]
        payload["risks"][0]["source_references"] = [{"document_id": "study-a", "chunk_id": "a-1", "page": 99}]
        service, _ = _service(payload)
        report = DecisionSupportAgent(service).generate_decision_report(_documents(), DecisionInput(decision_question="Which intervention?"))
        assert report.recommendation is None
        assert report.risks == []
        assert any("verifiable source" in note for note in report.uncertainty_notes)

    def test_invalid_gemini_json_raises_service_error(self) -> None:
        client = MagicMock()
        client.interactions.create.return_value = SimpleNamespace(output_text="{broken json")
        service = GeminiService(client=client, max_retries=0, load_env=False)
        report = DecisionSupportAgent(service).generate_decision_report(_documents(), DecisionInput(decision_question="Choose."))
        assert isinstance(report, DecisionReport)
        assert report.decision_question == "Choose."

    def test_empty_source_knowledge_is_rejected(self) -> None:
        service, client = _service(_response())
        with pytest.raises(ValueError, match="At least one"):
            DecisionSupportAgent(service).generate_decision_report([], DecisionInput(decision_question="Choose."))
        client.interactions.create.assert_not_called()

    def test_report_serializes_to_json(self) -> None:
        service, _ = _service(_response())
        report = DecisionSupportAgent(service).generate_decision_report(_documents(), DecisionInput(decision_question="Which intervention?"))
        dumped = report.model_dump(mode="json")
        assert dumped["recommendation"]["source_references"][0]["document_id"] == "study-a"
        assert json.loads(report.model_dump_json())["confidence"] == 0.7

