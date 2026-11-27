"""Unit tests for Evidence and Research Gap Analysis Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.gap_analysis_agent import GapAnalysisAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.schemas import (
    ContradictoryFinding,
    EvidenceItem,
    EvidenceReference,
    EvidenceType,
    ExtractedKnowledge,
    Finding,
    GapAnalysis,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    Limitation,
    Methodology,
    NodeType,
    PotentialResearchGap,
    RecurringLimitation,
    RelationshipType,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.prompts.gap_analysis_prompt import GAP_ANALYSIS_SYSTEM_PROMPT


def _mock_service(responses: list[object]) -> tuple[GeminiService, MagicMock]:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = responses
    service = GeminiService(
        client=mock_client,
        max_retries=0,
        retry_base_delay=0.0,
        retry_max_delay=0.0,
        load_env=False,
    )
    return service, mock_client


def _json_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(text=json.dumps(payload))


def _sample_papers() -> tuple[list[ExtractedKnowledge], ResearchSynthesis, KnowledgeGraph]:
    doc_1 = ExtractedKnowledge(
        document_id="paper-1",
        research_topic="Concept Retention",
        research_problem="How to retain technical concepts.",
        methodologies=[
            Methodology(
                name="Short-Term Quiz",
                description="Assesses retention after 24 hours.",
            )
        ],
        findings=[
            Finding(
                finding_id="f-1",
                statement="Retrieval quizzes boost 24h recall.",
                evidence="24h recall improved by 28%.",
                source_document_id="paper-1",
                source_chunk_id="p1-c1",
                page=2,
            ),
            Finding(
                finding_id="f-2",
                statement="Concept graphs benefit novices.",
                evidence="Novices gained 19% on synthesis tasks.",
                source_document_id="paper-1",
                source_chunk_id="p1-c2",
                page=4,
            ),
        ],
        limitations=[
            Limitation(
                description="Short 24-hour follow-up window.",
                source_references=[SourceReference(document_id="paper-1", chunk_id="p1-c3", page=6)],
            )
        ],
    )

    doc_2 = ExtractedKnowledge(
        document_id="paper-2",
        research_topic="Concept Retention",
        research_problem="Measuring retention under cognitive load.",
        methodologies=[
            Methodology(
                name="Uncontrolled Observational Study",
                description="Measures self-paced study without randomization.",
            )
        ],
        findings=[
            Finding(
                finding_id="f-1",
                statement="Concept graphs overwhelm novices without scaffolding.",
                evidence="Unscaffolded novices scored 11% lower.",
                source_document_id="paper-2",
                source_chunk_id="p2-c2",
                page=5,
            )
        ],
        limitations=[
            Limitation(
                description="Short 24-hour follow-up window.",
                source_references=[SourceReference(document_id="paper-2", chunk_id="p2-c4", page=8)],
            )
        ],
    )

    synthesis = ResearchSynthesis(
        document_ids=["paper-1", "paper-2"],
        contradictory_findings=[
            ContradictoryFinding(
                description="Conflicting results on novice gains from concept graphs.",
                is_genuine_contradiction=True,
                side_a_summary="Novices gained 19%.",
                side_a_document_ids=["paper-1"],
                side_a_finding_ids=["f-2"],
                side_a_evidence_references=[
                    EvidenceReference(document_id="paper-1", finding_id="f-2", chunk_id="p1-c2", page=4)
                ],
                side_b_summary="Novices scored 11% lower without scaffolding.",
                side_b_document_ids=["paper-2"],
                side_b_finding_ids=["f-1"],
                side_b_evidence_references=[
                    EvidenceReference(document_id="paper-2", finding_id="f-1", chunk_id="p2-c2", page=5)
                ],
            )
        ],
        recurring_limitations=[
            RecurringLimitation(
                description="Short 24-hour follow-up window.",
                supporting_document_ids=["paper-1", "paper-2"],
            )
        ],
    )

    graph = KnowledgeGraph(
        nodes=[
            GraphNode(
                node_id="finding:paper-1:f-2",
                node_type=NodeType.FINDING,
                label="Concept graphs benefit novices.",
                source_document_ids=["paper-1"],
            ),
            GraphNode(
                node_id="finding:paper-2:f-1",
                node_type=NodeType.FINDING,
                label="Concept graphs overwhelm novices without scaffolding.",
                source_document_ids=["paper-2"],
            ),
        ],
        edges=[
            GraphEdge(
                edge_id="edge-1",
                source_node_id="finding:paper-1:f-2",
                target_node_id="finding:paper-2:f-1",
                relationship_type=RelationshipType.CONTRADICTS,
                evidence="Novice outcomes diverge across studies.",
                source_document_ids=["paper-1", "paper-2"],
                source_chunk_ids=["p1-c2", "p2-c2"],
                page_references=[4, 5],
                confidence=0.95,
            )
        ],
    )
    return [doc_1, doc_2], synthesis, graph


class TestGapAnalysisAgent:
    def test_supporting_contradictory_limitations_and_qualified_gaps(self) -> None:
        docs, synthesis, graph = _sample_papers()

        llm_payload = {
            "methodological_weaknesses": [
                {
                    "description": "Lack of randomized longitudinal follow-up across cohorts.",
                    "affected_methodologies": ["Short-Term Quiz", "Uncontrolled Observational Study"],
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "supporting_evidence_ids": ["ev-1", "ev-2", "ev-3"],
                }
            ],
            "underexplored_areas": [
                {
                    "area": "Long-term (>30-day) scaffolded retention",
                    "description": "No research exists on multi-week retention with scaffolding.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "qualification": "",
                }
            ],
            "potential_research_gaps": [
                {
                    "title": "Longitudinal Effects of Scaffolded Concept Graphs on Novices",
                    "description": "Multi-week retention of scaffolded concept graphs appears underexplored, and longitudinal studies could clarify durability.",
                    "rationale": "Both papers used a 24-hour window and reported conflicting novice outcomes.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "supporting_evidence_ids": ["ev-2", "ev-3"],
                    "related_limitations": ["Short 24-hour follow-up window."],
                    "confidence": 0.78,
                    "uncertainty": "Only two papers were analyzed; scaffolding protocols differed.",
                    "qualification": "No research exists on this topic.",
                },
                {
                    "title": "Ungrounded Hallucinated Gap",
                    "description": "Invented gap with fake paper.",
                    "rationale": "Fabricated.",
                    "supporting_document_ids": ["fake-paper"],
                    "supporting_evidence_ids": ["ev-999"],
                    "related_limitations": [],
                    "confidence": 0.9,
                    "uncertainty": "None",
                    "qualification": "Fake",
                },
            ],
            "uncertainties": [],
        }

        service, mock_client = _mock_service([_json_response(llm_payload)])
        agent = GapAnalysisAgent(service)
        result = agent.analyze(docs, synthesis=synthesis, knowledge_graph=graph)

        assert isinstance(result, GapAnalysis)
        assert result.document_ids == ["paper-1", "paper-2"]

        assert len(result.supporting_evidence) == 1
        assert result.supporting_evidence[0].evidence_type == EvidenceType.SUPPORTING
        assert result.supporting_evidence[0].source_document_id == "paper-1"
        assert result.supporting_evidence[0].source_chunk_id == "p1-c1"
        assert result.supporting_evidence[0].page == 2

        assert len(result.contradictory_evidence) == 2
        assert all(ev.evidence_type == EvidenceType.CONTRADICTORY for ev in result.contradictory_evidence)

        assert len(result.recurring_limitations) == 1
        assert result.recurring_limitations[0].supporting_document_ids == ["paper-1", "paper-2"]

        assert len(result.methodological_weaknesses) == 1
        assert len(result.methodological_weaknesses[0].evidence_references) == 3

        assert len(result.underexplored_areas) == 1
        assert "no research exists" not in result.underexplored_areas[0].description.lower()
        assert "reviewed" in result.underexplored_areas[0].qualification.lower()

        # Ungrounded gap rejected; valid gap preserved and qualified
        assert len(result.potential_research_gaps) == 1
        gap = result.potential_research_gaps[0]
        assert isinstance(gap, PotentialResearchGap)
        assert gap.gap_id == "gap-1"
        assert gap.supporting_document_ids == ["paper-1", "paper-2"]
        assert gap.supporting_evidence_ids == ["ev-2", "ev-3"]
        assert gap.confidence == 0.78
        assert "no research exists" not in gap.qualification.lower()
        assert "reviewed" in gap.qualification.lower()
        assert gap.uncertainty

        _, call_kwargs = mock_client.models.generate_content.call_args
        assert call_kwargs["config"].system_instruction == GAP_ANALYSIS_SYSTEM_PROMPT

    def test_weak_evidence_and_missing_citations_lower_confidence_and_distinguish_from_contradiction(
        self,
    ) -> None:
        doc_missing = ExtractedKnowledge(
            document_id="doc-weak",
            research_topic="Study Aids",
            research_problem="Evaluate flashcard retention.",
            findings=[
                Finding(
                    finding_id="f-weak",
                    statement="Flashcards might help long-term memory.",
                    evidence="",
                    source_document_id="doc-weak",
                    source_chunk_id="",
                    page=None,
                )
            ],
            limitations=[Limitation(description="No control group.")],
        )
        doc_context_diff = ExtractedKnowledge(
            document_id="doc-strong",
            research_topic="Study Aids",
            research_problem="Evaluate flashcard retention in adults.",
            findings=[
                Finding(
                    finding_id="f-1",
                    statement="Flashcards improved retention in medical residents.",
                    evidence="Recall improved by 14%.",
                    source_document_id="doc-strong",
                    source_chunk_id="s-c1",
                    page=3,
                )
            ],
        )

        synthesis = ResearchSynthesis(
            document_ids=["doc-weak", "doc-strong"],
            contradictory_findings=[
                ContradictoryFinding(
                    description="Apparent variance between cohorts.",
                    is_genuine_contradiction=False,
                    contextual_differences="Different populations and study designs.",
                    side_a_summary="Weak unverified note.",
                    side_a_document_ids=["doc-weak"],
                    side_a_finding_ids=["f-weak"],
                    side_b_summary="Medical residents improved.",
                    side_b_document_ids=["doc-strong"],
                    side_b_finding_ids=["f-1"],
                )
            ],
        )

        llm_payload = {
            "methodological_weaknesses": [],
            "underexplored_areas": [],
            "potential_research_gaps": [
                {
                    "title": "Controlled Flashcard Evaluation",
                    "description": "Controlled trials on general populations appear underexplored.",
                    "rationale": "Doc-weak lacked a control group and supporting passage.",
                    "supporting_document_ids": ["doc-weak", "doc-strong"],
                    "supporting_evidence_ids": ["ev-1"],
                    "related_limitations": ["No control group."],
                    "confidence": 0.92,
                    "uncertainty": "",
                    "qualification": "Limited to the reviewed papers.",
                }
            ],
            "uncertainties": [],
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = GapAnalysisAgent(service)
        result = agent.analyze([doc_missing, doc_context_diff], synthesis=synthesis)

        # Contextual differences (is_genuine_contradiction=False) must NOT inflate contradictory_evidence;
        # Missing citation/evidence item is marked MISSING_EVIDENCE without inventing chunk/page IDs.
        assert result.contradictory_evidence == []
        missing_ev = result.supporting_evidence[0]
        assert isinstance(missing_ev, EvidenceItem)
        assert missing_ev.evidence_type == EvidenceType.MISSING_EVIDENCE
        assert missing_ev.source_chunk_id is None
        assert missing_ev.page is None

        gap = result.potential_research_gaps[0]
        assert gap.confidence <= 0.55
        assert "missing chunk/page citations" in gap.uncertainty.lower()
        assert any("non-contradictory divergence" in u.lower() for u in result.uncertainties)

    def test_incomplete_and_empty_collections_handled_safely(self) -> None:
        service, mock_client = _mock_service([])
        agent = GapAnalysisAgent(service)

        empty_result = agent.analyze([])
        mock_client.models.generate_content.assert_not_called()
        assert empty_result.document_ids == []
        assert empty_result.potential_research_gaps == []
        assert any("no extracted documents" in u.lower() for u in empty_result.uncertainties)

        # Single-document collection with LLM failure still returns deterministic evidence & uncertainty
        single_doc = ExtractedKnowledge(
            document_id="solo",
            research_topic="Solo Topic",
            research_problem="Solo Problem",
            findings=[],
            limitations=[Limitation(description="Single dataset only.")],
        )
        failing_service, _ = _mock_service([SimpleNamespace(text="{malformed")])
        failing_agent = GapAnalysisAgent(failing_service)

        solo_result = failing_agent.analyze([single_doc])
        assert solo_result.document_ids == ["solo"]
        assert any("fewer than two documents" in u.lower() for u in solo_result.uncertainties)
        assert any("contains no extracted findings" in u.lower() for u in solo_result.uncertainties)
        assert any("GeminiMalformedResponseError" in u for u in solo_result.uncertainties)
