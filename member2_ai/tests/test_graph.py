"""Unit tests for the Evidence-Backed Knowledge Graph Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.knowledge_graph_agent import KnowledgeGraphAgent
from member2_ai.agents.schemas import (
    CommonFinding,
    Concept,
    ContradictoryFinding,
    EvidenceReference,
    ExtractedKnowledge,
    Finding,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    Limitation,
    Methodology,
    NodeType,
    RecurringLimitation,
    RelationshipType,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.prompts.graph_prompt import GRAPH_RELATIONSHIP_SYSTEM_PROMPT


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


def _sample_documents() -> list[ExtractedKnowledge]:
    doc_1 = ExtractedKnowledge(
        document_id="paper-1",
        research_topic="Spaced Retrieval Learning",
        research_problem="How to retain technical knowledge rapidly.",
        concepts=[
            Concept(
                concept_id="concept-1",
                name="Active Recall",
                description="Retrieving information from memory during study.",
                source_chunk_ids=["p1-c1"],
                source_references=[SourceReference(document_id="paper-1", chunk_id="p1-c1", page=2)],
            ),
            Concept(
                concept_id="concept-2",
                name="Retrieval Practice",
                description="Testing oneself to strengthen memory traces.",
                source_chunk_ids=["p1-c2"],
                source_references=[SourceReference(document_id="paper-1", chunk_id="p1-c2", page=3)],
            ),
        ],
        methodologies=[
            Methodology(
                name="Randomized Study Trial",
                description="Compares active recall against passive review.",
                source_references=[SourceReference(document_id="paper-1", chunk_id="p1-c2", page=3)],
            )
        ],
        findings=[
            Finding(
                finding_id="f-1",
                statement="Active recall improves 7-day retention by 25%.",
                evidence="Delayed recall improved by 25% over passive reading.",
                source_document_id="paper-1",
                source_chunk_id="p1-c3",
                page=4,
            )
        ],
        limitations=[
            Limitation(
                description="Evaluated only on undergraduate STEM cohorts.",
                source_references=[SourceReference(document_id="paper-1", chunk_id="p1-c4", page=6)],
            )
        ],
    )

    doc_2 = ExtractedKnowledge(
        document_id="paper-2",
        research_topic="Adaptive Study Scheduling",
        research_problem="Optimizing review intervals for dense papers.",
        concepts=[
            Concept(
                concept_id="concept-1",
                name="  active   recall ",
                description="Repeatedly retrieving target concepts to reinforce retention and transfer.",
                source_chunk_ids=["p2-c1"],
                source_references=[SourceReference(document_id="paper-2", chunk_id="p2-c1", page=1)],
            )
        ],
        methodologies=[
            Methodology(
                name="Bayesian Memory Modeling",
                description="Models forgetting curves across learners.",
                source_references=[SourceReference(document_id="paper-2", chunk_id="p2-c2", page=5)],
            )
        ],
        findings=[
            Finding(
                finding_id="f-1",
                statement="Adaptive intervals improve 7-day retention.",
                evidence="Adaptive spacing raised 7-day test scores by 22%.",
                source_document_id="paper-2",
                source_chunk_id="p2-c3",
                page=7,
            ),
            Finding(
                finding_id="f-2",
                statement="Active recall lowered retention for overloaded novices.",
                evidence="Overloaded novices scored 8% lower without scaffolding.",
                source_document_id="paper-2",
                source_chunk_id="p2-c4",
                page=8,
            ),
        ],
        limitations=[
            Limitation(
                description="Evaluated only on undergraduate STEM cohorts.",
                source_references=[SourceReference(document_id="paper-2", chunk_id="p2-c5", page=9)],
            )
        ],
    )
    return [doc_1, doc_2]


class TestKnowledgeGraphAgent:
    def test_node_and_edge_generation_and_json_contract(self) -> None:
        docs = _sample_documents()
        llm_payload = {
            "relationships": [
                {
                    "source_node_id": "concept:retrieval-practice",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "IS_A",
                    "evidence": "Retrieval practice is a form of active recall testing.",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": ["p1-c2"],
                    "page_references": [3],
                    "confidence": 0.9,
                },
                {
                    "source_node_id": "method:randomized-study-trial",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "USES",
                    "evidence": "Compares active recall against passive review.",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": ["p1-c2"],
                    "page_references": [3],
                    "confidence": 0.88,
                },
                {
                    "source_node_id": "method:bayesian-memory-modeling",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "DEPENDS_ON",
                    "evidence": "Models forgetting curves based on recall attempts.",
                    "source_document_ids": ["paper-2"],
                    "source_chunk_ids": ["p2-c2"],
                    "page_references": [5],
                    "confidence": 0.82,
                },
            ]
        }

        service, mock_client = _mock_service([_json_response(llm_payload)])
        agent = KnowledgeGraphAgent(service)
        graph = agent.build_graph(docs)

        assert isinstance(graph, KnowledgeGraph)
        node_types = {n.node_type for n in graph.nodes}
        assert node_types == {
            NodeType.RESEARCH_PAPER,
            NodeType.CONCEPT,
            NodeType.METHODOLOGY,
            NodeType.FINDING,
            NodeType.RESEARCH_GAP,
        }

        rel_types = {e.relationship_type for e in graph.edges}
        assert RelationshipType.IS_A in rel_types
        assert RelationshipType.USES in rel_types
        assert RelationshipType.DEPENDS_ON in rel_types
        assert RelationshipType.SUPPORTS in rel_types
        assert RelationshipType.RELATED_TO in rel_types

        json_payload = graph.to_json_dict()
        assert isinstance(json_payload, dict)
        assert "nodes" in json_payload and "edges" in json_payload
        json.dumps(json_payload)  # Must be strictly JSON-serializable for Member 3

        _, call_kwargs = mock_client.models.generate_content.call_args
        assert call_kwargs["config"].system_instruction == GRAPH_RELATIONSHIP_SYSTEM_PROMPT

    def test_duplicate_node_handling_merges_source_document_ids(self) -> None:
        docs = _sample_documents()
        service, _ = _mock_service([_json_response({"relationships": []})])
        agent = KnowledgeGraphAgent(service)

        graph = agent.build_graph(docs)

        active_recall_nodes = [
            n for n in graph.nodes if n.node_type == NodeType.CONCEPT and n.node_id == "concept:active-recall"
        ]
        assert len(active_recall_nodes) == 1
        assert active_recall_nodes[0].source_document_ids == ["paper-1", "paper-2"]
        assert "reinforce retention and transfer" in active_recall_nodes[0].description

        gap_nodes = [n for n in graph.nodes if n.node_type == NodeType.RESEARCH_GAP]
        assert len(gap_nodes) == 1
        assert gap_nodes[0].source_document_ids == ["paper-1", "paper-2"]

    def test_invalid_edge_endpoints_and_unsupported_edges_rejected(self) -> None:
        docs = _sample_documents()[:1]
        llm_payload = {
            "relationships": [
                {
                    "source_node_id": "concept:nonexistent",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "IS_A",
                    "evidence": "Invalid source endpoint.",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": ["p1-c1"],
                    "page_references": [2],
                    "confidence": 0.9,
                },
                {
                    "source_node_id": "concept:active-recall",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "RELATED_TO",
                    "evidence": "Self loop should be rejected.",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": [],
                    "page_references": [],
                    "confidence": 0.5,
                },
                {
                    "source_node_id": "concept:retrieval-practice",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "SUPPORTS",
                    "evidence": "   ",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": [],
                    "page_references": [],
                    "confidence": 0.8,
                },
                {
                    "source_node_id": "concept:retrieval-practice",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "IS_A",
                    "evidence": "Claimed from invented paper.",
                    "source_document_ids": ["invented-paper"],
                    "source_chunk_ids": ["invented-chunk"],
                    "page_references": [999],
                    "confidence": 0.8,
                },
            ]
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = KnowledgeGraphAgent(service)
        graph = agent.build_graph(docs)

        node_ids = {n.node_id for n in graph.nodes}
        for edge in graph.edges:
            assert edge.source_node_id in node_ids
            assert edge.target_node_id in node_ids
            assert edge.source_node_id != edge.target_node_id

        assert len(graph.warnings) == 4

        # Direct Pydantic KnowledgeGraph validation also enforces endpoint existence
        with pytest.raises(ValidationError, match="unknown target_node_id"):
            KnowledgeGraph(
                nodes=[
                    GraphNode(
                        node_id="n1",
                        node_type=NodeType.CONCEPT,
                        label="Test",
                        description="Desc",
                        source_document_ids=["paper-1"],
                    )
                ],
                edges=[
                    GraphEdge(
                        edge_id="e1",
                        source_node_id="n1",
                        target_node_id="missing-node",
                        relationship_type=RelationshipType.RELATED_TO,
                        evidence="Backed by doc.",
                        source_document_ids=["paper-1"],
                    )
                ],
            )

    def test_evidence_preservation_and_hallucinated_ref_filtering(self) -> None:
        docs = _sample_documents()[:1]
        llm_payload = {
            "relationships": [
                {
                    "source_node_id": "finding:paper-1:f-1",
                    "target_node_id": "concept:active-recall",
                    "relationship_type": "SUPPORTS",
                    "evidence": "Delayed recall improved by 25% over passive reading.",
                    "source_document_ids": ["paper-1", "fake-doc"],
                    "source_chunk_ids": ["p1-c3", "fake-chunk"],
                    "page_references": [4, 999],
                    "confidence": 0.92,
                }
            ]
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = KnowledgeGraphAgent(service)
        graph = agent.build_graph(docs)

        matching = [
            e
            for e in graph.edges
            if e.source_node_id == "finding:paper-1:f-1"
            and e.target_node_id == "concept:active-recall"
            and e.relationship_type == RelationshipType.SUPPORTS
        ]
        assert len(matching) == 1
        edge = matching[0]
        assert edge.evidence == "Delayed recall improved by 25% over passive reading."
        assert edge.source_document_ids == ["paper-1"]
        assert edge.source_chunk_ids == ["p1-c3"]
        assert edge.page_references == [4]
        assert edge.confidence == 0.92

    def test_cross_document_relationships_from_synthesis(self) -> None:
        docs = _sample_documents()
        synthesis = ResearchSynthesis(
            document_ids=["paper-1", "paper-2"],
            common_findings=[
                CommonFinding(
                    description="Both papers report 7-day retention gains from recall-based study.",
                    supporting_document_ids=["paper-1", "paper-2"],
                    supporting_finding_ids=["f-1"],
                    evidence_references=[
                        EvidenceReference(
                            document_id="paper-1",
                            finding_id="f-1",
                            chunk_id="p1-c3",
                            page=4,
                        ),
                        EvidenceReference(
                            document_id="paper-2",
                            finding_id="f-1",
                            chunk_id="p2-c3",
                            page=7,
                        ),
                    ],
                )
            ],
            contradictory_findings=[
                ContradictoryFinding(
                    description="Active recall improved retention in paper-1 but lowered scores for overloaded novices in paper-2.",
                    is_genuine_contradiction=True,
                    side_a_summary="Improved retention by 25%.",
                    side_a_document_ids=["paper-1"],
                    side_a_finding_ids=["f-1"],
                    side_a_evidence_references=[
                        EvidenceReference(
                            document_id="paper-1",
                            finding_id="f-1",
                            chunk_id="p1-c3",
                            page=4,
                        )
                    ],
                    side_b_summary="Lowered retention by 8% for overloaded novices.",
                    side_b_document_ids=["paper-2"],
                    side_b_finding_ids=["f-2"],
                    side_b_evidence_references=[
                        EvidenceReference(
                            document_id="paper-2",
                            finding_id="f-2",
                            chunk_id="p2-c4",
                            page=8,
                        )
                    ],
                )
            ],
            recurring_limitations=[
                RecurringLimitation(
                    description="Evaluated only on undergraduate STEM cohorts.",
                    supporting_document_ids=["paper-1", "paper-2"],
                )
            ],
        )

        service, _ = _mock_service([_json_response({"relationships": []})])
        agent = KnowledgeGraphAgent(service)
        graph = agent.build_graph(docs, synthesis=synthesis)

        cross_supports = [
            e
            for e in graph.edges
            if e.source_node_id == "finding:paper-1:f-1"
            and e.target_node_id == "finding:paper-2:f-1"
            and e.relationship_type == RelationshipType.SUPPORTS
        ]
        assert len(cross_supports) == 1
        assert cross_supports[0].source_document_ids == ["paper-1", "paper-2"]
        assert cross_supports[0].source_chunk_ids == ["p1-c3", "p2-c3"]
        assert cross_supports[0].page_references == [4, 7]

        cross_contradicts = [
            e
            for e in graph.edges
            if e.source_node_id == "finding:paper-1:f-1"
            and e.target_node_id == "finding:paper-2:f-2"
            and e.relationship_type == RelationshipType.CONTRADICTS
        ]
        assert len(cross_contradicts) == 1
        assert cross_contradicts[0].source_document_ids == ["paper-1", "paper-2"]
        assert cross_contradicts[0].source_chunk_ids == ["p1-c3", "p2-c4"]
        assert cross_contradicts[0].page_references == [4, 8]

    def test_empty_graph_input_returns_empty_graph_without_api_call(self) -> None:
        service, mock_client = _mock_service([])
        agent = KnowledgeGraphAgent(service)

        graph = agent.build_graph([], synthesis=None)

        mock_client.models.generate_content.assert_not_called()
        assert graph.nodes == []
        assert graph.edges == []
        assert graph.warnings == []
        assert graph.to_json_dict() == {"nodes": [], "edges": [], "warnings": []}

    def test_gemini_failure_preserves_deterministic_graph_with_warning(self) -> None:
        docs = _sample_documents()[:1]
        service, _ = _mock_service([SimpleNamespace(text="{bad json")])
        agent = KnowledgeGraphAgent(service)

        graph = agent.build_graph(docs)

        assert len(graph.nodes) > 0
        assert len(graph.edges) > 0
        assert any("GeminiMalformedResponseError" in w for w in graph.warnings)
