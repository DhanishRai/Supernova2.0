"""Unit tests for the Cross-Paper Synthesis Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.schemas import (
    ExtractedKnowledge,
    Finding,
    Limitation,
    Methodology,
    ResearchSynthesis,
    SourceReference,
)
from member2_ai.agents.synthesis_agent import SynthesisAgent
from member2_ai.prompts.synthesis_prompt import SYNTHESIS_SYSTEM_PROMPT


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


def _make_paper(
    doc_id: str,
    *,
    topic: str = "Knowledge Internalization",
    problem: str = "How to retain dense research faster.",
    finding_id: str = "finding-1",
    statement: str = "Active recall improves retention.",
    evidence: str = "Participants improved by 20%.",
    chunk_id: str = "chunk-1",
    page: int | None = 2,
    methodology_name: str = "Controlled Trial",
    methodology_desc: str = "Randomized study across learners.",
    limitation_desc: str = "Small sample size.",
) -> ExtractedKnowledge:
    refs = (
        [SourceReference(document_id=doc_id, chunk_id=chunk_id, page=page, quote=evidence)]
        if chunk_id
        else []
    )
    return ExtractedKnowledge(
        document_id=doc_id,
        research_topic=topic,
        research_problem=problem,
        objectives=["Evaluate retention outcomes."],
        findings=[
            Finding(
                finding_id=finding_id,
                statement=statement,
                evidence=evidence,
                source_document_id=doc_id if chunk_id else "",
                source_chunk_id=chunk_id,
                page=page,
                source_references=refs,
            )
        ],
        methodologies=[
            Methodology(
                name=methodology_name,
                description=methodology_desc,
                tools_or_datasets=["StudyBench"],
            )
        ],
        limitations=[Limitation(description=limitation_desc)],
    )


class TestSynthesisAgent:
    def test_two_papers_with_similar_findings_and_preserved_citations(self) -> None:
        paper_a = _make_paper(
            "paper-a",
            finding_id="finding-1",
            statement="Spaced retrieval improves delayed recall.",
            evidence="Delayed recall rose from 62% to 84%.",
            chunk_id="a-c2",
            page=3,
        )
        paper_b = _make_paper(
            "paper-b",
            finding_id="finding-1",
            statement="Spaced retrieval boosts long-term retention.",
            evidence="7-day retention improved by 21 points.",
            chunk_id="b-c5",
            page=6,
        )

        llm_payload = {
            "common_topics": [
                {
                    "topic": "Spaced Retrieval Learning",
                    "description": "Both papers study spaced retrieval for technical retention.",
                    "supporting_document_ids": ["paper-a", "paper-b"],
                    "finding_refs": [
                        {"document_id": "paper-a", "finding_id": "finding-1"},
                        {"document_id": "paper-b", "finding_id": "finding-1"},
                    ],
                }
            ],
            "common_findings": [
                {
                    "description": "Spaced retrieval consistently improves delayed recall.",
                    "supporting_document_ids": ["paper-a", "paper-b"],
                    "finding_refs": [
                        {"document_id": "paper-a", "finding_id": "finding-1"},
                        {"document_id": "paper-b", "finding_id": "finding-1"},
                    ],
                }
            ],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [],
            "research_trends": [
                {
                    "trend": "Shift Toward Spaced Active Recall",
                    "description": "Studies converge on active recall over passive re-reading.",
                    "supporting_document_ids": ["paper-a", "paper-b"],
                    "finding_refs": [],
                }
            ],
            "uncertainties": [],
        }

        service, mock_client = _mock_service([_json_response(llm_payload)])
        agent = SynthesisAgent(service)
        result = agent.synthesize([paper_a, paper_b])

        assert isinstance(result, ResearchSynthesis)
        assert result.document_ids == ["paper-a", "paper-b"]
        assert len(result.common_topics) == 1
        assert len(result.common_findings) == 1

        cf = result.common_findings[0]
        assert cf.supporting_document_ids == ["paper-a", "paper-b"]
        assert cf.supporting_finding_ids == ["finding-1"]
        assert len(cf.evidence_references) == 2
        assert (cf.evidence_references[0].document_id, cf.evidence_references[0].chunk_id, cf.evidence_references[0].page) == (
            "paper-a",
            "a-c2",
            3,
        )
        assert (cf.evidence_references[1].document_id, cf.evidence_references[1].chunk_id, cf.evidence_references[1].page) == (
            "paper-b",
            "b-c5",
            6,
        )
        assert result.coverage.synthesized_document_ids == ["paper-a", "paper-b"]
        assert result.coverage.omitted_document_ids == []

        _, call_kwargs = mock_client.models.generate_content.call_args
        assert call_kwargs["config"].system_instruction == SYNTHESIS_SYSTEM_PROMPT

    def test_two_papers_with_contradictory_findings_and_contextual_distinction(self) -> None:
        paper_1 = _make_paper(
            "paper-1",
            finding_id="f-10",
            statement="Dense chunking improves comprehension scores.",
            evidence="Comprehension increased by 18% on graduate biology texts.",
            chunk_id="p1-c3",
            page=4,
        )
        paper_2 = _make_paper(
            "paper-2",
            finding_id="f-22",
            statement="Dense chunking lowers comprehension scores.",
            evidence="Novice undergraduates scored 9% lower under dense chunking.",
            chunk_id="p2-c7",
            page=9,
        )

        llm_payload = {
            "common_topics": [],
            "common_findings": [],
            "contradictory_findings": [
                {
                    "description": "Conflicting effect of dense chunking on comprehension.",
                    "is_genuine_contradiction": False,
                    "contextual_differences": "Paper-1 tested graduate biology learners while Paper-2 tested novice undergraduates.",
                    "side_a_summary": "Dense chunking improves comprehension for advanced learners.",
                    "side_a_document_ids": ["paper-1"],
                    "side_a_finding_refs": [{"document_id": "paper-1", "finding_id": "f-10"}],
                    "side_b_summary": "Dense chunking reduces comprehension for novices.",
                    "side_b_document_ids": ["paper-2"],
                    "side_b_finding_refs": [{"document_id": "paper-2", "finding_id": "f-22"}],
                }
            ],
            "methodology_comparisons": [],
            "recurring_limitations": [],
            "research_trends": [],
            "uncertainties": [],
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = SynthesisAgent(service)
        result = agent.synthesize([paper_1, paper_2])

        assert len(result.contradictory_findings) == 1
        c = result.contradictory_findings[0]
        assert c.is_genuine_contradiction is False
        assert "graduate biology" in (c.contextual_differences or "")
        assert c.side_a_document_ids == ["paper-1"]
        assert c.side_a_finding_ids == ["f-10"]
        assert c.side_a_evidence_references[0].chunk_id == "p1-c3"
        assert c.side_a_evidence_references[0].page == 4
        assert c.side_b_document_ids == ["paper-2"]
        assert c.side_b_finding_ids == ["f-22"]
        assert c.side_b_evidence_references[0].chunk_id == "p2-c7"
        assert c.side_b_evidence_references[0].page == 9
        assert c.supporting_document_ids == ["paper-1", "paper-2"]
        assert c.supporting_finding_ids == ["f-10", "f-22"]
        assert len(c.evidence_references) == 2

    def test_different_methodologies_and_recurring_limitations(self) -> None:
        paper_1 = _make_paper(
            "doc-1",
            finding_id="f-1",
            chunk_id="c1",
            page=1,
            methodology_name="Zero-Shot Prompting",
            methodology_desc="Evaluates un-tuned LLM responses.",
            limitation_desc="Evaluated only on English datasets.",
        )
        paper_2 = _make_paper(
            "doc-2",
            finding_id="f-2",
            chunk_id="c2",
            page=5,
            methodology_name="Fine-Tuned LoRA",
            methodology_desc="Trains lightweight adapters on domain pairs.",
            limitation_desc="Limited to English-language corpora.",
        )

        llm_payload = {
            "common_topics": [],
            "common_findings": [
                {
                    "description": "Single-paper claim wrongly tagged as common.",
                    "supporting_document_ids": ["doc-1"],
                    "finding_refs": [{"document_id": "doc-1", "finding_id": "f-1"}],
                }
            ],
            "contradictory_findings": [],
            "methodology_comparisons": [
                {
                    "methodology_name": "Zero-Shot vs. Fine-Tuned LoRA",
                    "description": "Doc-1 uses zero-shot inference whereas Doc-2 adapts weights with LoRA.",
                    "approach_differences": "Training compute cost vs. domain specialization.",
                    "supporting_document_ids": ["doc-1", "doc-2"],
                    "finding_refs": [
                        {"document_id": "doc-1", "finding_id": "f-1"},
                        {"document_id": "doc-2", "finding_id": "f-2"},
                    ],
                }
            ],
            "recurring_limitations": [
                {
                    "description": "Evaluation restricted to English-language corpora.",
                    "supporting_document_ids": ["doc-1", "doc-2"],
                    "finding_refs": [],
                },
                {
                    "description": "Single-paper limitation should be filtered.",
                    "supporting_document_ids": ["doc-1"],
                    "finding_refs": [],
                },
            ],
            "research_trends": [],
            "uncertainties": [],
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = SynthesisAgent(service)
        result = agent.synthesize([paper_1, paper_2])

        assert len(result.methodology_comparisons) == 1
        assert result.methodology_comparisons[0].methodology_name == "Zero-Shot vs. Fine-Tuned LoRA"
        assert "LoRA" in (result.methodology_comparisons[0].description)
        assert result.methodology_comparisons[0].supporting_document_ids == ["doc-1", "doc-2"]

        assert len(result.recurring_limitations) == 1
        assert result.recurring_limitations[0].supporting_document_ids == ["doc-1", "doc-2"]

        # Single-source agreement claim must be rejected by grounding
        assert result.common_findings == []
        assert any("single-source" in u.lower() for u in result.uncertainties)

    def test_single_document_input_avoids_cross_paper_claims(self) -> None:
        solo = _make_paper("solo-doc", finding_id="f-1", chunk_id="c1", page=1)
        service, mock_client = _mock_service([])
        agent = SynthesisAgent(service)

        result = agent.synthesize([solo])

        mock_client.models.generate_content.assert_not_called()
        assert result.document_ids == ["solo-doc"]
        assert result.common_topics == []
        assert result.common_findings == []
        assert result.contradictory_findings == []
        assert result.recurring_limitations == []
        assert result.coverage.total_documents_supplied == 1
        assert result.coverage.synthesized_document_ids == ["solo-doc"]
        assert result.coverage.omitted_document_ids == []
        assert any("one document" in u.lower() for u in result.uncertainties)

    def test_missing_source_references_tracked_without_fabrication(self) -> None:
        paper_1 = _make_paper(
            "doc-missing-ref",
            finding_id="f-noref",
            statement="Concept maps reduced study time.",
            evidence="Study time dropped by 15%.",
            chunk_id="",
            page=None,
        )
        paper_2 = _make_paper(
            "doc-valid-ref",
            finding_id="f-valid",
            statement="Concept maps reduced review time.",
            evidence="Review time fell by 18%.",
            chunk_id="v-c2",
            page=3,
        )

        llm_payload = {
            "common_topics": [],
            "common_findings": [
                {
                    "description": "Concept maps reduce study and review time.",
                    "supporting_document_ids": ["doc-missing-ref", "doc-valid-ref"],
                    "finding_refs": [
                        {"document_id": "doc-missing-ref", "finding_id": "f-noref"},
                        {"document_id": "doc-valid-ref", "finding_id": "f-valid"},
                        {"document_id": "doc-valid-ref", "finding_id": "invented-fid"},
                    ],
                }
            ],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [],
            "research_trends": [],
            "uncertainties": [],
        }

        service, _ = _mock_service([_json_response(llm_payload)])
        agent = SynthesisAgent(service)
        result = agent.synthesize([paper_1, paper_2])

        assert len(result.common_findings) == 1
        refs = result.common_findings[0].evidence_references
        assert len(refs) == 2
        assert refs[0].document_id == "doc-missing-ref"
        assert refs[0].finding_id == "f-noref"
        assert refs[0].chunk_id is None
        assert refs[0].page is None
        assert "invented-fid" not in result.common_findings[0].supporting_finding_ids

        contrib_map = {c.document_id: c for c in result.coverage.document_contributions}
        assert contrib_map["doc-missing-ref"].has_missing_source_references is True
        assert contrib_map["doc-valid-ref"].has_missing_source_references is False
        assert any("missing chunk or page source references" in u for u in result.uncertainties)

    def test_multiple_document_coverage_and_hierarchical_batching(self) -> None:
        papers = [
            _make_paper(f"doc-{i}", finding_id=f"f-{i}", chunk_id=f"c-{i}", page=i)
            for i in range(1, 5)
        ]

        batch_1_payload = {
            "common_topics": [
                {
                    "topic": "Batch 1 Topic",
                    "description": "Shared across doc-1 and doc-2.",
                    "supporting_document_ids": ["doc-1", "doc-2"],
                    "finding_refs": [],
                }
            ],
            "common_findings": [],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [],
            "research_trends": [],
            "uncertainties": [],
        }
        batch_2_payload = {
            "common_topics": [],
            "common_findings": [],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [],
            "research_trends": [],
            "uncertainties": [],
        }
        merged_payload = {
            "common_topics": [
                {
                    "topic": "Knowledge Internalization",
                    "description": "All four papers investigate rapid knowledge retention.",
                    "supporting_document_ids": ["doc-1", "doc-2", "doc-3", "doc-4"],
                    "finding_refs": [],
                }
            ],
            "common_findings": [
                {
                    "description": "Active recall improves retention across all cohorts.",
                    "supporting_document_ids": ["doc-1", "doc-3", "doc-4"],
                    "finding_refs": [
                        {"document_id": "doc-1", "finding_id": "f-1"},
                        {"document_id": "doc-3", "finding_id": "f-3"},
                        {"document_id": "doc-4", "finding_id": "f-4"},
                    ],
                }
            ],
            "contradictory_findings": [],
            "methodology_comparisons": [],
            "recurring_limitations": [
                {
                    "description": "Small sample size across all four studies.",
                    "supporting_document_ids": ["doc-1", "doc-2", "doc-3", "doc-4"],
                    "finding_refs": [],
                }
            ],
            "research_trends": [],
            "uncertainties": [],
        }

        service, mock_client = _mock_service(
            [
                _json_response(batch_1_payload),
                _json_response(batch_2_payload),
                _json_response(merged_payload),
            ]
        )
        agent = SynthesisAgent(service, batch_size=2)
        result = agent.synthesize(papers)

        # 2 batch calls + 1 hierarchical merge call
        assert mock_client.models.generate_content.call_count == 3
        assert result.document_ids == ["doc-1", "doc-2", "doc-3", "doc-4"]
        assert result.coverage.total_documents_supplied == 4
        assert result.coverage.synthesized_document_ids == ["doc-1", "doc-2", "doc-3", "doc-4"]
        assert result.coverage.omitted_document_ids == []
        assert result.coverage.total_batches == 2
        assert result.coverage.failed_batches == 0
        assert len(result.common_findings) == 1
        assert result.common_findings[0].supporting_document_ids == ["doc-1", "doc-3", "doc-4"]

    def test_invalid_gemini_output_tracks_omitted_documents_and_uncertainties(self) -> None:
        papers = [
            _make_paper("doc-1", finding_id="f-1", chunk_id="c1", page=1),
            _make_paper("doc-2", finding_id="f-2", chunk_id="c2", page=2),
        ]

        service, _ = _mock_service([SimpleNamespace(text="{invalid json")])
        agent = SynthesisAgent(service)
        result = agent.synthesize(papers)

        assert result.document_ids == ["doc-1", "doc-2"]
        assert result.common_findings == []
        assert result.coverage.total_documents_supplied == 2
        assert result.coverage.synthesized_document_ids == []
        assert result.coverage.omitted_document_ids == ["doc-1", "doc-2"]
        assert result.coverage.failed_batches == 1
        assert all(not c.included_in_synthesis for c in result.coverage.document_contributions)
        assert any("GeminiMalformedResponseError" in u for u in result.uncertainties)
