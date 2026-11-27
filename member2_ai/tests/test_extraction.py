"""Unit tests for the Research Extraction Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.extraction_agent import UNKNOWN_VALUE, ExtractionAgent
from member2_ai.agents.gemini_service import GeminiService
from member2_ai.agents.schemas import DocumentChunk, ExtractedKnowledge
from member2_ai.prompts.extraction_prompt import EXTRACTION_SYSTEM_PROMPT


def _mock_service(responses: list[object], *, max_retries: int = 0) -> tuple[GeminiService, MagicMock]:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = responses
    service = GeminiService(
        client=mock_client,
        max_retries=max_retries,
        retry_base_delay=0.0,
        retry_max_delay=0.0,
        load_env=False,
    )
    return service, mock_client


def _json_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(text=json.dumps(payload))


class TestExtractionAgent:
    def test_successful_extraction_single_batch(self) -> None:
        chunks = [
            DocumentChunk(
                document_id="paper-1",
                chunk_id="c1",
                page=1,
                text=(
                    "We study automated concept mapping for rapid knowledge internalization. "
                    "Our objective is to build evidence-grounded study graphs."
                ),
            ),
            DocumentChunk(
                document_id="paper-1",
                chunk_id="c2",
                page=2,
                text=(
                    "Using Spaced Retrieval Graphs, recall improved by 31% on unseen material. "
                    "However, our evaluation only covered STEM textbooks."
                ),
            ),
        ]

        batch_payload = {
            "research_topic": "Automated Knowledge Internalization",
            "research_problem": "Learners struggle to retain dense technical literature quickly.",
            "objectives": ["Build evidence-grounded study graphs."],
            "concepts": [
                {
                    "name": "Spaced Retrieval Graph",
                    "description": "A concept dependency graph paired with spaced retrieval prompts.",
                    "importance": "Core learning representation",
                    "source_chunk_ids": ["c1", "c2"],
                }
            ],
            "methodologies": [
                {
                    "name": "Chunk-Grounded Extraction",
                    "description": "Extracts structured claims from paginated text chunks.",
                    "tools_or_datasets": ["STEM-Bench"],
                    "source_chunk_ids": ["c1"],
                }
            ],
            "findings": [
                {
                    "statement": "Spaced Retrieval Graphs improved recall by 31%.",
                    "evidence": "Using Spaced Retrieval Graphs, recall improved by 31% on unseen material.",
                    "confidence": "high",
                    "source_chunk_id": "c2",
                    "page": 2,
                }
            ],
            "limitations": [
                {
                    "description": "Evaluation only covered STEM textbooks.",
                    "impact": "Humanities generalization is untested.",
                    "source_chunk_ids": ["c2"],
                }
            ],
        }

        service, mock_client = _mock_service([_json_response(batch_payload)])
        agent = ExtractionAgent(service, batch_size=4)

        result = agent.extract_document(chunks)

        assert isinstance(result, ExtractedKnowledge)
        assert result.document_id == "paper-1"
        assert result.research_topic == "Automated Knowledge Internalization"
        assert result.research_problem == "Learners struggle to retain dense technical literature quickly."
        assert result.objectives == ["Build evidence-grounded study graphs."]
        assert result.processing_errors == []

        assert len(result.concepts) == 1
        concept = result.concepts[0]
        assert concept.concept_id == "concept-1"
        assert concept.name == "Spaced Retrieval Graph"
        assert concept.description == "A concept dependency graph paired with spaced retrieval prompts."
        assert concept.source_chunk_ids == ["c1", "c2"]

        assert len(result.findings) == 1
        finding = result.findings[0]
        assert finding.finding_id == "finding-1"
        assert finding.statement == "Spaced Retrieval Graphs improved recall by 31%."
        assert finding.evidence == "Using Spaced Retrieval Graphs, recall improved by 31% on unseen material."
        assert finding.source_document_id == "paper-1"
        assert finding.page == 2
        assert finding.source_chunk_id == "c2"
        assert len(finding.source_references) == 1

        assert len(result.methodologies) == 1
        assert len(result.limitations) == 1

        _, call_kwargs = mock_client.models.generate_content.call_args
        assert call_kwargs["config"].system_instruction == EXTRACTION_SYSTEM_PROMPT
        assert "chunk_id=c1" in call_kwargs["contents"]
        assert "chunk_id=c2" in call_kwargs["contents"]

    def test_multiple_chunks_from_one_document_batched(self) -> None:
        chunks = [
            DocumentChunk(document_id="doc-a", chunk_id="c1", page=1, text="Intro chunk text."),
            DocumentChunk(document_id="doc-a", chunk_id="c2", page=2, text="Methods chunk text."),
            DocumentChunk(document_id="doc-a", chunk_id="c3", page=3, text="Results chunk text."),
        ]

        batch_1 = {
            "research_topic": "Multi-Agent Study Systems",
            "research_problem": "Manual note-taking is slow.",
            "objectives": ["Automate structured extraction"],
            "concepts": [
                {
                    "name": "Chunking",
                    "description": "Splitting documents into bounded segments.",
                    "source_chunk_ids": ["c1"],
                }
            ],
            "methodologies": [
                {
                    "name": "Batched Extraction",
                    "description": "Processes subsets of chunks sequentially.",
                    "tools_or_datasets": ["Dataset-X"],
                    "source_chunk_ids": ["c2"],
                }
            ],
            "findings": [],
            "limitations": [],
        }
        batch_2 = {
            "research_topic": "Unknown",
            "research_problem": "Unknown",
            "objectives": ["Automate structured extraction", "Preserve source citations"],
            "concepts": [],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Batched extraction achieved 95% citation accuracy.",
                    "evidence": "Results chunk text.",
                    "source_chunk_id": "c3",
                    "page": 3,
                }
            ],
            "limitations": [
                {
                    "description": "Small evaluation corpus.",
                    "source_chunk_ids": ["c3"],
                }
            ],
        }

        service, mock_client = _mock_service([_json_response(batch_1), _json_response(batch_2)])
        agent = ExtractionAgent(service, batch_size=2)

        result = agent.extract_document(chunks)

        assert mock_client.models.generate_content.call_count == 2
        assert result.document_id == "doc-a"
        assert result.research_topic == "Multi-Agent Study Systems"
        assert result.research_problem == "Manual note-taking is slow."
        assert result.objectives == ["Automate structured extraction", "Preserve source citations"]
        assert len(result.concepts) == 1
        assert len(result.methodologies) == 1
        assert len(result.findings) == 1
        assert result.findings[0].page == 3
        assert result.findings[0].source_chunk_id == "c3"
        assert len(result.limitations) == 1

    def test_multiple_documents_grouped_and_extracted_separately(self) -> None:
        chunks = [
            DocumentChunk(document_id="doc-1", chunk_id="d1-c1", page=1, text="Doc 1 content."),
            DocumentChunk(document_id="doc-2", chunk_id="d2-c1", page=4, text="Doc 2 content."),
            DocumentChunk(document_id="doc-1", chunk_id="d1-c2", page=2, text="Doc 1 part 2."),
        ]

        doc1_payload = {
            "research_topic": "Topic One",
            "research_problem": "Problem One",
            "objectives": [],
            "concepts": [],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Doc 1 finding.",
                    "evidence": "Doc 1 content.",
                    "source_chunk_id": "d1-c1",
                    "page": 1,
                }
            ],
            "limitations": [],
        }
        doc2_payload = {
            "research_topic": "Topic Two",
            "research_problem": "Problem Two",
            "objectives": [],
            "concepts": [],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Doc 2 finding.",
                    "evidence": "Doc 2 content.",
                    "source_chunk_id": "d2-c1",
                    "page": 4,
                }
            ],
            "limitations": [],
        }

        service, _ = _mock_service([_json_response(doc1_payload), _json_response(doc2_payload)])
        agent = ExtractionAgent(service, batch_size=4)

        results = agent.extract(chunks)

        assert len(results) == 2
        assert results[0].document_id == "doc-1"
        assert results[0].findings[0].source_document_id == "doc-1"
        assert results[1].document_id == "doc-2"
        assert results[1].findings[0].source_document_id == "doc-2"
        assert results[1].findings[0].page == 4

        with pytest.raises(ValueError, match="single document_id"):
            agent.extract_document(chunks)

    def test_missing_objectives_and_findings_use_empty_or_unknown_values(self) -> None:
        chunks = [
            DocumentChunk(
                document_id="doc-minimal",
                chunk_id="c1",
                page=1,
                text="Background section without explicit objectives or results.",
            )
        ]

        minimal_payload = {
            "research_topic": "",
            "research_problem": "",
            "objectives": [],
            "concepts": [],
            "methodologies": [],
            "findings": [],
            "limitations": [],
        }

        service, _ = _mock_service([_json_response(minimal_payload)])
        agent = ExtractionAgent(service)

        result = agent.extract_document(chunks)

        assert result.research_topic == UNKNOWN_VALUE
        assert result.research_problem == UNKNOWN_VALUE
        assert result.objectives == []
        assert result.findings == []
        assert result.concepts == []
        assert result.processing_errors == []

    def test_malformed_gemini_output_records_chunk_errors(self) -> None:
        chunks = [
            DocumentChunk(document_id="doc-bad", chunk_id="c1", page=1, text="First chunk."),
            DocumentChunk(document_id="doc-bad", chunk_id="c2", page=2, text="Second chunk."),
        ]

        service, _ = _mock_service([SimpleNamespace(text="{malformed json")])
        agent = ExtractionAgent(service, batch_size=4)

        result = agent.extract_document(chunks)

        assert result.document_id == "doc-bad"
        assert result.research_problem == UNKNOWN_VALUE
        assert result.findings == []
        assert len(result.processing_errors) == 2
        assert [err.chunk_id for err in result.processing_errors] == ["c1", "c2"]
        assert all(err.document_id == "doc-bad" for err in result.processing_errors)
        assert all(err.error_type == "GeminiMalformedResponseError" for err in result.processing_errors)
        assert result.processing_errors[0].page == 1
        assert result.processing_errors[1].page == 2

    def test_source_reference_preservation_and_hallucination_guard(self) -> None:
        chunks = [
            DocumentChunk(
                document_id="doc-ground",
                chunk_id="real-c1",
                page=7,
                text="Accuracy reached 88.5% under zero-shot prompting.",
            )
        ]

        # Model returns an incorrect page (999) for real-c1 and a hallucinated chunk ID for a concept
        hallucinated_payload = {
            "research_topic": "Zero-Shot Evaluation",
            "research_problem": "Measure zero-shot accuracy.",
            "objectives": [],
            "concepts": [
                {
                    "name": "Zero-Shot Prompting",
                    "description": "Evaluating models without task-specific demonstrations.",
                    "source_chunk_ids": ["real-c1", "invented-c99"],
                }
            ],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Zero-shot accuracy reached 88.5%.",
                    "evidence": "Accuracy reached 88.5% under zero-shot prompting.",
                    "source_chunk_id": "real-c1",
                    "page": 999,
                },
                {
                    "statement": "Ungrounded claim.",
                    "evidence": "",
                    "source_chunk_id": "invented-c99",
                    "page": 42,
                },
            ],
            "limitations": [],
        }

        service, _ = _mock_service([_json_response(hallucinated_payload)])
        agent = ExtractionAgent(service)

        result = agent.extract_document(chunks)

        assert result.concepts[0].source_chunk_ids == ["real-c1"]
        assert len(result.concepts[0].source_references) == 1
        assert result.concepts[0].source_references[0].page == 7

        grounded_finding = result.findings[0]
        assert grounded_finding.source_document_id == "doc-ground"
        assert grounded_finding.source_chunk_id == "real-c1"
        assert grounded_finding.page == 7  # Corrected to chunk's true page, never 999

        ungrounded_finding = result.findings[1]
        assert ungrounded_finding.source_chunk_id == ""
        assert ungrounded_finding.source_document_id == ""
        assert ungrounded_finding.page is None
        assert ungrounded_finding.source_references == []

    def test_partial_batch_failure_preserves_good_batches_and_reports_failed_chunks(self) -> None:
        chunks = [
            DocumentChunk(document_id="doc-partial", chunk_id="c1", page=1, text="Good chunk."),
            DocumentChunk(document_id="doc-partial", chunk_id="c2", page=2, text="Failing chunk."),
            DocumentChunk(document_id="doc-partial", chunk_id="c3", page=3, text="Also failing."),
        ]

        good_payload = {
            "research_topic": "Partial Resilience",
            "research_problem": "Recover when some API calls fail.",
            "objectives": ["Keep valid chunks when another batch fails."],
            "concepts": [],
            "methodologies": [],
            "findings": [
                {
                    "statement": "Batch 1 succeeded cleanly.",
                    "evidence": "Good chunk.",
                    "source_chunk_id": "c1",
                    "page": 1,
                }
            ],
            "limitations": [],
        }
        api_error = genai_errors.ServerError(
            503,
            {"error": {"code": 503, "message": "Backend unavailable", "status": "UNAVAILABLE"}},
        )

        service, _ = _mock_service(
            [_json_response(good_payload), api_error, api_error],
            max_retries=0,
        )
        agent = ExtractionAgent(service, batch_size=1)

        result = agent.extract_document(chunks)

        assert len(result.findings) == 1
        assert result.findings[0].source_chunk_id == "c1"
        assert len(result.processing_errors) == 2
        assert [err.chunk_id for err in result.processing_errors] == ["c2", "c3"]
        assert [err.batch_index for err in result.processing_errors] == [1, 2]
        assert all(err.error_type == "GeminiAPIError" for err in result.processing_errors)

    def test_duplicate_concept_handling_merges_sources_and_keeps_richest_description(self) -> None:
        chunks = [
            DocumentChunk(document_id="doc-dup", chunk_id="c1", page=1, text="Mentions Contrastive Loss."),
            DocumentChunk(document_id="doc-dup", chunk_id="c2", page=4, text="Defines Contrastive Loss deeply."),
        ]

        batch_1 = {
            "research_topic": "Representation Learning",
            "research_problem": "Align embeddings across modalities.",
            "objectives": [],
            "concepts": [
                {
                    "name": "Contrastive Loss",
                    "description": "A loss function for embeddings.",
                    "source_chunk_ids": ["c1"],
                }
            ],
            "methodologies": [],
            "findings": [],
            "limitations": [],
        }
        batch_2 = {
            "research_topic": "Unknown",
            "research_problem": "Unknown",
            "objectives": [],
            "concepts": [
                {
                    "name": "  contrastive   loss ",
                    "description": "An objective that pulls positive pairs together and pushes negative pairs apart.",
                    "importance": "Primary training objective",
                    "source_chunk_ids": ["c2"],
                }
            ],
            "methodologies": [],
            "findings": [],
            "limitations": [],
        }

        service, _ = _mock_service([_json_response(batch_1), _json_response(batch_2)])
        agent = ExtractionAgent(service, batch_size=1)

        result = agent.extract_document(chunks)

        assert len(result.concepts) == 1
        concept = result.concepts[0]
        assert concept.concept_id == "concept-1"
        assert concept.name == "Contrastive Loss"
        assert (
            concept.description
            == "An objective that pulls positive pairs together and pushes negative pairs apart."
        )
        assert concept.importance == "Primary training objective"
        assert concept.source_chunk_ids == ["c1", "c2"]
        assert [(ref.chunk_id, ref.page) for ref in concept.source_references] == [("c1", 1), ("c2", 4)]
