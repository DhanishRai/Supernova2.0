"""Unit tests for LangGraph multi-agent workflow orchestration."""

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

from member2_ai.agents.extraction_agent import ExtractionAgent
from member2_ai.agents.gap_analysis_agent import GapAnalysisAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.knowledge_graph_agent import KnowledgeGraphAgent
from member2_ai.agents.schemas import (
    DocumentChunk,
    ExtractedKnowledge,
    Finding,
    GapAnalysis,
    KnowledgeGraph,
    Limitation,
    Methodology,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.agents.synthesis_agent import SynthesisAgent
from member2_ai.orchestrator.state import ProcessingStatus, WorkflowResult
from member2_ai.orchestrator.workflow import ResearchWorkflow


def _mock_gemini_service(responses: list[object]) -> tuple[GeminiService, MagicMock]:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = responses
    service = GeminiService(
        client=mock_client,
        max_retries=0,
        retry_base_delay=0.0,
        retry_max_delay=0.0,
        load_env=False,
    )
    return service, mock_client


def _json_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(output_text=json.dumps(payload))


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            document_id="paper-1",
            chunk_id="p1-c1",
            page=2,
            text="Spaced retrieval improved 7-day recall by 24% in STEM learners.",
        ),
        DocumentChunk(
            document_id="paper-2",
            chunk_id="p2-c1",
            page=5,
            text="Spaced retrieval raised retention by 20%, though limited to short follow-ups.",
        ),
    ]


def _make_workflow_responses() -> list[SimpleNamespace]:
    extract_1 = _json_response(
        {
            "research_topic": "Spaced Retrieval Learning",
            "research_problem": "Retaining dense technical concepts.",
            "objectives": ["Measure 7-day recall gains."],
            "concepts": [
                {
                    "name": "Spaced Retrieval",
                    "description": "Retrieving concepts across spaced intervals.",
                    "source_chunk_ids": ["p1-c1"],
                }
            ],
            "methodologies": [
                {
                    "name": "Controlled Quiz Trial",
                    "description": "Randomized study comparing quiz vs rereading.",
                    "tools_or_datasets": ["STEM-Quiz"],
                    "source_chunk_ids": ["p1-c1"],
                }
            ],
            "findings": [
                {
                    "statement": "Spaced retrieval improved 7-day recall by 24%.",
                    "evidence": "Spaced retrieval improved 7-day recall by 24% in STEM learners.",
                    "source_chunk_id": "p1-c1",
                    "page": 2,
                }
            ],
            "limitations": [
                {
                    "description": "Short 7-day follow-up window.",
                    "source_chunk_ids": ["p1-c1"],
                }
            ],
        }
    )
    extract_2 = _json_response(
        {
            "research_topic": "Spaced Retrieval Learning",
            "research_problem": "Optimizing spaced review intervals.",
            "objectives": ["Verify retention across cohorts."],
            "concepts": [
                {
                    "name": "Spaced Retrieval",
                    "description": "Testing memory at expanding intervals.",
                    "source_chunk_ids": ["p2-c1"],
                }
            ],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Spaced retrieval raised retention by 20%.",
                    "evidence": "Spaced retrieval raised retention by 20%, though limited to short follow-ups.",
                    "source_chunk_id": "p2-c1",
                    "page": 5,
                }
            ],
            "limitations": [
                {
                    "description": "Short 7-day follow-up window.",
                    "source_chunk_ids": ["p2-c1"],
                }
            ],
        }
    )
    synthesis_resp = _json_response(
        {
            "common_topics": [
                {
                    "topic": "Spaced Retrieval Learning",
                    "description": "Both papers study spaced retrieval.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "finding_refs": [
                        {"document_id": "paper-1", "finding_id": "finding-1"},
                        {"document_id": "paper-2", "finding_id": "finding-1"},
                    ],
                }
            ],
            "common_findings": [
                {
                    "description": "Spaced retrieval improves retention across both cohorts.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "finding_refs": [
                        {"document_id": "paper-1", "finding_id": "finding-1"},
                        {"document_id": "paper-2", "finding_id": "finding-1"},
                    ],
                }
            ],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [
                {
                    "description": "Short 7-day follow-up window.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "finding_refs": [],
                }
            ],
            "research_trends": [],
            "uncertainties": [],
        }
    )
    graph_resp = _json_response(
        {
            "relationships": [
                {
                    "source_node_id": "method:controlled-quiz-trial",
                    "target_node_id": "concept:spaced-retrieval",
                    "relationship_type": "USES",
                    "evidence": "Controlled Quiz Trial evaluates spaced retrieval.",
                    "source_document_ids": ["paper-1"],
                    "source_chunk_ids": ["p1-c1"],
                    "page_references": [2],
                    "confidence": 0.9,
                }
            ]
        }
    )
    gap_resp = _json_response(
        {
            "methodological_weaknesses": [
                {
                    "description": "Follow-up duration capped at 7 days.",
                    "affected_methodologies": ["Controlled Quiz Trial"],
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "supporting_evidence_ids": ["ev-1", "ev-2"],
                }
            ],
            "underexplored_areas": [
                {
                    "area": "Multi-month retention tracking",
                    "description": "Retention beyond 7 days is not reported in the reviewed papers.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "qualification": "Scoped to the 2 reviewed papers.",
                }
            ],
            "potential_research_gaps": [
                {
                    "title": "Long-Term Spaced Retrieval Durability",
                    "description": "Longitudinal durability beyond 7 days appears underexplored in the reviewed papers.",
                    "rationale": "Both papers share a 7-day follow-up limitation.",
                    "supporting_document_ids": ["paper-1", "paper-2"],
                    "supporting_evidence_ids": ["ev-1", "ev-2"],
                    "related_limitations": ["Short 7-day follow-up window."],
                    "confidence": 0.75,
                    "uncertainty": "Only two papers were reviewed.",
                    "qualification": "Scoped strictly to the 2 reviewed papers.",
                }
            ],
            "uncertainties": [],
        }
    )
    return [extract_1, extract_2, synthesis_resp, graph_resp, gap_resp]


class TestResearchWorkflow:
    def test_single_document_full_agent_workflow_with_controlled_gemini_responses(self) -> None:
        chunk = DocumentChunk(
            document_id="offline-paper",
            chunk_id="offline-c1",
            page=1,
            text="A short classroom trial found improved delayed recall after spaced retrieval.",
        )
        responses = {
            "_BatchExtractionResponse": {
                "research_topic": "Spaced retrieval",
                "research_problem": "Whether retrieval improves delayed recall.",
                "objectives": ["Measure delayed recall."],
                "concepts": [{
                    "name": "Spaced retrieval",
                    "description": "Recall practice separated over time.",
                    "source_chunk_ids": ["offline-c1"],
                }],
                "methodologies": [{
                    "name": "Classroom trial",
                    "description": "A classroom comparison of retrieval and rereading.",
                    "source_chunk_ids": ["offline-c1"],
                }],
                "findings": [{
                    "statement": "Spaced retrieval improved delayed recall.",
                    "evidence": "The retrieval group recalled more after one week.",
                    "source_chunk_id": "offline-c1",
                    "page": 1,
                }],
                "limitations": [{
                    "description": "The follow-up lasted one week.",
                    "source_chunk_ids": ["offline-c1"],
                }],
            },
            "_GraphRelationshipsResponse": {"relationships": []},
            "_GapAnalysisLLMResponse": {
                "methodological_weaknesses": [],
                "underexplored_areas": [],
                "potential_research_gaps": [],
                "uncertainties": [],
            },
        }
        client = MagicMock()

        def respond(**request):
            schema_name = request["response_format"]["title"]
            return _json_response(responses[schema_name])

        client.interactions.create.side_effect = respond
        service = GeminiService(
            client=client,
            model="offline-test-model",
            max_retries=0,
            retry_base_delay=0,
            retry_max_delay=0,
            load_env=False,
        )

        result = ResearchWorkflow(gemini_service=service).run([chunk])

        assert result.processing_status == ProcessingStatus.COMPLETED
        assert [doc.document_id for doc in result.extracted_knowledge] == ["offline-paper"]
        assert result.extracted_knowledge[0].findings[0].source_references[0] == SourceReference(
            document_id="offline-paper", chunk_id="offline-c1", page=1,
            quote="The retrieval group recalled more after one week.",
        )
        assert result.synthesis is not None
        assert result.synthesis.document_ids == ["offline-paper"]
        assert result.knowledge_graph is not None and result.knowledge_graph.nodes
        assert result.gap_analysis is not None
        assert result.node_statuses == {
            "extraction": "completed",
            "synthesis": "completed",
            "knowledge_graph": "completed",
            "gap_analysis": "completed",
            "consolidation": "completed",
        }
        assert result.processing_errors == []
        assert client.interactions.create.call_count == 3
        json.dumps(result.to_json_dict())

    def test_complete_multi_document_workflow_and_deduplicated_chunks(self) -> None:
        # Include a duplicate chunk to verify deduplication prevents redundant Gemini calls.
        # Graph and gap agents are mocked to avoid non-deterministic parallel-branch call ordering.
        chunks = [*_sample_chunks(), _sample_chunks()[0]]

        # Only extraction (2 calls) + synthesis (1 call) go through the Gemini mock.
        responses = _make_workflow_responses()
        gemini_responses = responses[:3]  # extract_1, extract_2, synthesis_resp
        service, mock_client = _mock_gemini_service(gemini_responses)

        from member2_ai.agents.schemas import GraphNode, NodeType, PotentialResearchGap

        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        graph_agent.build_graph.return_value = KnowledgeGraph(
            nodes=[
                GraphNode(
                    node_id="concept:spaced-retrieval",
                    node_type=NodeType.CONCEPT,
                    label="Spaced Retrieval",
                    description="Retrieving concepts across spaced intervals.",
                    source_document_ids=["paper-1", "paper-2"],
                )
            ],
            edges=[],
        )

        gap_agent = MagicMock(spec=GapAnalysisAgent)
        gap_agent.analyze.return_value = GapAnalysis(
            document_ids=["paper-1", "paper-2"],
            potential_research_gaps=[
                PotentialResearchGap(
                    gap_id="gap-1",
                    title="Long-Term Spaced Retrieval Durability",
                    description=(
                        "Longitudinal durability beyond 7 days appears underexplored "
                        "in the reviewed papers."
                    ),
                    rationale="Both papers share a 7-day follow-up limitation.",
                    supporting_document_ids=["paper-1", "paper-2"],
                    confidence=0.75,
                    uncertainty="Only two papers were reviewed.",
                    qualification="Scoped strictly to the 2 reviewed papers.",
                )
            ],
        )

        workflow = ResearchWorkflow(
            gemini_service=service,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )

        result = workflow.run(chunks)

        assert isinstance(result, WorkflowResult)
        assert result.processing_status == ProcessingStatus.COMPLETED
        assert result.document_ids == ["paper-1", "paper-2"]
        assert result.processing_errors == []
        assert len(result.extracted_knowledge) == 2
        assert result.synthesis is not None
        assert len(result.synthesis.common_findings) == 1
        assert result.knowledge_graph is not None
        assert len(result.knowledge_graph.nodes) > 0
        assert result.gap_analysis is not None
        assert len(result.gap_analysis.potential_research_gaps) == 1

        assert result.node_statuses == {
            "extraction": "completed",
            "synthesis": "completed",
            "knowledge_graph": "completed",
            "gap_analysis": "completed",
            "consolidation": "completed",
        }
        assert result.document_coverage["paper-1"]["synthesized"] is True
        assert result.document_coverage["paper-2"]["in_knowledge_graph"] is True
        assert result.document_coverage["paper-2"]["in_gap_analysis"] is True

        # 2 extractions + 1 synthesis = 3 Gemini calls (graph + gap use mocked agents)
        assert mock_client.interactions.create.call_count == 3

        json_payload = result.to_json_dict()
        assert json_payload["processing_status"] == "completed"
        json.dumps(json_payload)

    def test_invalid_or_empty_input_returns_structured_failure(self) -> None:
        service, mock_client = _mock_gemini_service([])
        workflow = ResearchWorkflow(gemini_service=service)

        result = workflow.run([])

        mock_client.interactions.create.assert_not_called()
        assert result.processing_status == ProcessingStatus.FAILED
        assert result.extracted_knowledge == []
        assert result.synthesis is None
        assert result.knowledge_graph is None
        assert result.gap_analysis is None
        assert len(result.processing_errors) == 1
        assert result.processing_errors[0].stage == "input_validation"

    def test_extraction_failure_skips_downstream_agents(self) -> None:
        extraction_agent = MagicMock(spec=ExtractionAgent)
        extraction_agent.extract.side_effect = RuntimeError("Extraction crashed")
        synthesis_agent = MagicMock(spec=SynthesisAgent)
        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        gap_agent = MagicMock(spec=GapAnalysisAgent)

        workflow = ResearchWorkflow(
            extraction_agent=extraction_agent,
            synthesis_agent=synthesis_agent,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )

        result = workflow.run(_sample_chunks())

        assert result.processing_status == ProcessingStatus.FAILED
        assert result.node_statuses["extraction"] == "failed"
        assert result.node_statuses["synthesis"] == "skipped"
        assert result.node_statuses["knowledge_graph"] == "skipped"
        assert result.node_statuses["gap_analysis"] == "skipped"
        assert result.processing_errors[0].stage == "extraction"
        assert result.processing_errors[0].error_type == "RuntimeError"

        synthesis_agent.synthesize.assert_not_called()
        graph_agent.build_graph.assert_not_called()
        gap_agent.analyze.assert_not_called()

    def test_synthesis_failure_preserves_extraction_and_runs_parallel_branches(self) -> None:
        extracted = [
            ExtractedKnowledge(
                document_id="paper-1",
                research_topic="Topic",
                research_problem="Problem",
                findings=[
                    Finding(
                        finding_id="f-1",
                        statement="Claim 1",
                        evidence="Evidence 1",
                        source_document_id="paper-1",
                        source_chunk_id="p1-c1",
                        page=2,
                    )
                ],
            )
        ]
        extraction_agent = MagicMock(spec=ExtractionAgent)
        extraction_agent.extract.return_value = extracted

        synthesis_agent = MagicMock(spec=SynthesisAgent)
        synthesis_agent.synthesize.side_effect = RuntimeError("Synthesis boom")

        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        graph_agent.build_graph.return_value = KnowledgeGraph(nodes=[], edges=[])

        gap_agent = MagicMock(spec=GapAnalysisAgent)
        gap_agent.analyze.return_value = GapAnalysis(document_ids=["paper-1"])

        workflow = ResearchWorkflow(
            extraction_agent=extraction_agent,
            synthesis_agent=synthesis_agent,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )

        result = workflow.run(_sample_chunks()[:1])

        assert result.processing_status == ProcessingStatus.PARTIAL_SUCCESS
        assert len(result.extracted_knowledge) == 1
        assert result.synthesis is None
        assert result.knowledge_graph is not None
        assert result.gap_analysis is not None
        assert result.node_statuses["synthesis"] == "failed"
        assert result.node_statuses["knowledge_graph"] == "completed"
        assert result.node_statuses["gap_analysis"] == "completed"
        assert any(e.stage == "synthesis" for e in result.processing_errors)

    def test_graph_branch_failure_preserves_gap_analysis_and_synthesis(self) -> None:
        extracted = [
            ExtractedKnowledge(
                document_id="paper-1",
                research_topic="Topic",
                research_problem="Problem",
            )
        ]
        extraction_agent = MagicMock(spec=ExtractionAgent)
        extraction_agent.extract.return_value = extracted

        synthesis_agent = MagicMock(spec=SynthesisAgent)
        synthesis_agent.synthesize.return_value = ResearchSynthesis(document_ids=["paper-1"])

        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        graph_agent.build_graph.side_effect = ValueError("Graph construction failure")

        gap_agent = MagicMock(spec=GapAnalysisAgent)
        gap_agent.analyze.return_value = GapAnalysis(document_ids=["paper-1"])

        workflow = ResearchWorkflow(
            extraction_agent=extraction_agent,
            synthesis_agent=synthesis_agent,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )

        result = workflow.run(_sample_chunks()[:1])

        assert result.processing_status == ProcessingStatus.PARTIAL_SUCCESS
        assert result.extracted_knowledge == extracted
        assert result.synthesis is not None
        assert result.knowledge_graph is None
        assert result.gap_analysis is not None
        assert result.node_statuses["knowledge_graph"] == "failed"
        assert result.node_statuses["gap_analysis"] == "completed"
        assert any(
            e.stage == "knowledge_graph" and e.error_type == "ValueError"
            for e in result.processing_errors
        )

    def test_gap_analysis_branch_failure_preserves_knowledge_graph(self) -> None:
        extracted = [
            ExtractedKnowledge(
                document_id="paper-1",
                research_topic="Topic",
                research_problem="Problem",
            )
        ]
        extraction_agent = MagicMock(spec=ExtractionAgent)
        extraction_agent.extract.return_value = extracted

        synthesis_agent = MagicMock(spec=SynthesisAgent)
        synthesis_agent.synthesize.return_value = ResearchSynthesis(document_ids=["paper-1"])

        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        graph_agent.build_graph.return_value = KnowledgeGraph(nodes=[], edges=[])

        gap_agent = MagicMock(spec=GapAnalysisAgent)
        gap_agent.analyze.side_effect = RuntimeError("Gap analysis failure")

        workflow = ResearchWorkflow(
            extraction_agent=extraction_agent,
            synthesis_agent=synthesis_agent,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )

        result = workflow.run(_sample_chunks()[:1])

        assert result.processing_status == ProcessingStatus.PARTIAL_SUCCESS
        assert result.synthesis is not None
        assert result.knowledge_graph is not None
        assert result.gap_analysis is None
        assert result.node_statuses["knowledge_graph"] == "completed"
        assert result.node_statuses["gap_analysis"] == "failed"
        assert any(e.stage == "gap_analysis" for e in result.processing_errors)

    def test_partial_extraction_chunk_errors_flow_to_final_output(self) -> None:
        chunks = [
            DocumentChunk(document_id="paper-1", chunk_id="c1", page=1, text="Valid chunk."),
            DocumentChunk(document_id="paper-1", chunk_id="c2", page=2, text="Broken chunk."),
        ]
        # Batch size 1 -> c1 succeeds, c2 fails; downstream synthesis/graph/gap still run
        responses = [
            _json_response(
                {
                    "research_topic": "Topic",
                    "research_problem": "Problem",
                    "objectives": [],
                    "concepts": [],
                    "methodologies": [
                        {
                            "name": "Method A",
                            "description": "Desc",
                            "source_chunk_ids": ["c1"],
                        }
                    ],
                    "findings": [
                        {
                            "statement": "Finding 1",
                            "evidence": "Valid chunk.",
                            "source_chunk_id": "c1",
                            "page": 1,
                        }
                    ],
                    "limitations": [],
                }
            ),
            SimpleNamespace(output_text="{bad json"),
            _json_response({"relationships": []}),
            _json_response(
                {
                    "methodological_weaknesses": [],
                    "underexplored_areas": [],
                    "potential_research_gaps": [],
                    "uncertainties": [],
                }
            ),
        ]
        service, _ = _mock_gemini_service(responses)
        workflow = ResearchWorkflow(
            gemini_service=service,
            extraction_agent=ExtractionAgent(service, batch_size=1),
        )

        result = workflow.run(chunks)

        assert result.processing_status == ProcessingStatus.PARTIAL_SUCCESS
        assert len(result.extracted_knowledge) == 1
        assert result.node_statuses["extraction"] == "partial_success"
        assert any(
            e.stage == "extraction" and "c2" in e.chunk_ids
            for e in result.processing_errors
        )
        assert result.document_coverage["paper-1"]["extraction_errors"] == 1

    def test_injected_workflow_runs_inline_without_background_threads(self) -> None:
        extracted = [ExtractedKnowledge(document_id="paper-1", research_problem="Offline workflow.")]
        extraction_agent = MagicMock(spec=ExtractionAgent)
        extraction_agent.extract.return_value = extracted
        synthesis_agent = MagicMock(spec=SynthesisAgent)
        synthesis_agent.synthesize.return_value = ResearchSynthesis(document_ids=["paper-1"])
        graph_agent = MagicMock(spec=KnowledgeGraphAgent)
        graph_agent.build_graph.return_value = KnowledgeGraph(nodes=[], edges=[])
        gap_agent = MagicMock(spec=GapAnalysisAgent)
        gap_agent.analyze.return_value = GapAnalysis(document_ids=["paper-1"])

        workflow = ResearchWorkflow(
            extraction_agent=extraction_agent,
            synthesis_agent=synthesis_agent,
            knowledge_graph_agent=graph_agent,
            gap_analysis_agent=gap_agent,
        )
        result = workflow.run(_sample_chunks()[:1])

        assert result.processing_status == ProcessingStatus.COMPLETED
        assert result.extracted_knowledge == extracted
        assert all(result.node_statuses[name] == "completed" for name in (
            "extraction", "synthesis", "knowledge_graph", "gap_analysis", "consolidation"
        ))
