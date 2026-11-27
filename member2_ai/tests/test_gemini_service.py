"""Unit tests for Member 2 Pydantic schemas and GeminiService."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2_ai.agents.gemini_service import (
    DEFAULT_GEMINI_MODEL,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiMalformedResponseError,
    GeminiRateLimitError,
    GeminiService,
    GeminiTimeoutError,
    GeminiValidationError,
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


def _sample_extracted_knowledge_dict() -> dict:
    return {
        "document_id": "doc-001",
        "research_problem": "How can multi-agent systems accelerate technical knowledge retention?",
        "objectives": [
            "Extract structured concepts and claims from dense technical documents.",
            "Preserve chunk-level provenance for every extracted item.",
        ],
        "concepts": [
            {
                "name": "Retrieval-Augmented Synthesis",
                "definition": "Combining chunked document retrieval with structured LLM synthesis.",
                "importance": "Grounds generated learning artifacts in verifiable source text.",
                "source_references": [
                    {
                        "document_id": "doc-001",
                        "chunk_id": "chunk-1",
                        "page": 2,
                        "quote": "Chunk-level grounding reduces unsupported claims.",
                    }
                ],
            }
        ],
        "findings": [
            {
                "claim": "Structured extraction improved recall by 24% on unseen sections.",
                "evidence": "Evaluated across 40 technical papers with human rubric scoring.",
                "confidence": "high",
                "source_references": [
                    {
                        "document_id": "doc-001",
                        "chunk_id": "chunk-4",
                        "page": 5,
                    }
                ],
            }
        ],
        "methodologies": [
            {
                "name": "Two-Stage Schema Extraction",
                "description": "Chunk documents by section before validating JSON outputs via Pydantic.",
                "tools_or_datasets": ["Gemini API", "Pydantic v2", "ArXiv-Tech40"],
                "source_references": [
                    {
                        "document_id": "doc-001",
                        "chunk_id": "chunk-2",
                        "page": 3,
                    }
                ],
            }
        ],
        "limitations": [
            {
                "description": "Evaluated primarily on English-language computer science papers.",
                "impact": "Cross-domain multilingual generalization remains unverified.",
                "source_references": [
                    {
                        "document_id": "doc-001",
                        "chunk_id": "chunk-7",
                        "page": 8,
                    }
                ],
            }
        ],
    }


def _make_mock_client(side_effect_or_texts) -> MagicMock:
    client = MagicMock()
    if callable(side_effect_or_texts) or isinstance(side_effect_or_texts, list):
        client.models.generate_content.side_effect = side_effect_or_texts
    else:
        client.models.generate_content.return_value = SimpleNamespace(text=side_effect_or_texts)
    return client


class TestSchemas:
    def test_document_chunk_valid_and_invalid(self) -> None:
        chunk = DocumentChunk(
            document_id="doc-1",
            chunk_id="chunk-0",
            text="Structured learning pipelines extract core concepts.",
            page=1,
        )
        assert chunk.document_id == "doc-1"
        assert chunk.chunk_id == "chunk-0"
        assert chunk.page == 1

        with pytest.raises(ValidationError):
            DocumentChunk(document_id="doc-1", chunk_id="chunk-0", text="   ", page=1)

        with pytest.raises(ValidationError):
            DocumentChunk(document_id="doc-1", chunk_id="chunk-0", text="valid", page=-1)

    def test_extracted_knowledge_validation_with_source_references(self) -> None:
        payload = _sample_extracted_knowledge_dict()
        knowledge = ExtractedKnowledge.model_validate(payload)

        assert knowledge.document_id == "doc-001"
        assert len(knowledge.objectives) == 2
        assert isinstance(knowledge.concepts[0], Concept)
        assert isinstance(knowledge.findings[0], Finding)
        assert isinstance(knowledge.methodologies[0], Methodology)
        assert isinstance(knowledge.limitations[0], Limitation)
        assert isinstance(knowledge.concepts[0].source_references[0], SourceReference)
        assert knowledge.concepts[0].source_references[0].chunk_id == "chunk-1"
        assert knowledge.findings[0].source_references[0].page == 5

    def test_extracted_knowledge_rejects_missing_or_blank_required_fields(self) -> None:
        payload = _sample_extracted_knowledge_dict()
        payload["research_problem"] = "   "
        with pytest.raises(ValidationError):
            ExtractedKnowledge.model_validate(payload)

        del payload["research_problem"]
        with pytest.raises(ValidationError):
            ExtractedKnowledge.model_validate(payload)


class TestGeminiServiceInitialization:
    def test_missing_api_key_raises_configuration_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
            GeminiService(load_env=False)

        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
            GeminiService(load_env=False)

    def test_initializes_without_making_api_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")

        with patch("member2_ai.agents.gemini_service.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            service = GeminiService(load_env=False)

            assert service.model == "gemini-2.5-pro"
            mock_client_cls.assert_called_once()
            _, kwargs = mock_client_cls.call_args
            assert kwargs["api_key"] == "fake-test-key"
            assert kwargs["http_options"].timeout == 30000
            mock_client.models.generate_content.assert_not_called()

    def test_defaults_model_when_env_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
        monkeypatch.delenv("GEMINI_MODEL", raising=False)

        with patch("member2_ai.agents.gemini_service.genai.Client"):
            service = GeminiService(load_env=False)
            assert service.model == DEFAULT_GEMINI_MODEL


class TestGeminiServiceStructuredGeneration:
    def test_generate_json_parses_valid_response_and_separates_prompt_from_content(self) -> None:
        expected_dict = _sample_extracted_knowledge_dict()
        mock_client = _make_mock_client(json.dumps(expected_dict))
        service = GeminiService(client=mock_client, model="gemini-2.5-flash", load_env=False)

        system_prompt = "You are a knowledge extraction agent. Return strict JSON."
        chunk_content = "Document doc-001 chunk-1 (page 2): Chunk-level grounding reduces unsupported claims."

        result = service.generate_json(
            chunk_content,
            ExtractedKnowledge,
            system_prompt=system_prompt,
            model="gemini-2.5-pro",
        )

        assert isinstance(result, ExtractedKnowledge)
        assert result.document_id == "doc-001"
        assert result.concepts[0].name == "Retrieval-Augmented Synthesis"

        mock_client.models.generate_content.assert_called_once()
        _, call_kwargs = mock_client.models.generate_content.call_args
        assert call_kwargs["model"] == "gemini-2.5-pro"
        assert call_kwargs["contents"] == chunk_content
        assert call_kwargs["config"].system_instruction == system_prompt
        assert call_kwargs["config"].response_mime_type == "application/json"
        assert call_kwargs["config"].response_schema is ExtractedKnowledge

    def test_malformed_json_raises_without_retry(self) -> None:
        mock_client = _make_mock_client("{bad json")
        sleeps: list[float] = []
        service = GeminiService(
            client=mock_client,
            max_retries=3,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        with pytest.raises(GeminiMalformedResponseError):
            service.generate_json("Some input text", ExtractedKnowledge)

        assert mock_client.models.generate_content.call_count == 1
        assert sleeps == []

    def test_empty_response_raises_malformed_error(self) -> None:
        mock_client = _make_mock_client("   ")
        service = GeminiService(client=mock_client, max_retries=2, load_env=False)

        with pytest.raises(GeminiMalformedResponseError):
            service.generate_json("Some input text", ExtractedKnowledge)

    def test_schema_validation_error_raises_without_retry(self) -> None:
        invalid_schema_json = json.dumps({"document_id": "doc-001"})  # missing research_problem
        mock_client = _make_mock_client(invalid_schema_json)
        sleeps: list[float] = []
        service = GeminiService(
            client=mock_client,
            max_retries=3,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        with pytest.raises(GeminiValidationError):
            service.generate_json("Some input text", ExtractedKnowledge)

        assert mock_client.models.generate_content.call_count == 1
        assert sleeps == []


class TestGeminiServiceRetryAndErrorHandling:
    def test_rate_limit_retries_with_bounded_exponential_backoff_then_succeeds(self) -> None:
        rate_limit_err = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        valid_resp = SimpleNamespace(text=json.dumps(_sample_extracted_knowledge_dict()))
        mock_client = _make_mock_client([rate_limit_err, rate_limit_err, valid_resp])
        sleeps: list[float] = []

        service = GeminiService(
            client=mock_client,
            max_retries=3,
            retry_base_delay=1.0,
            retry_max_delay=4.0,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        result = service.generate_json("Extract knowledge.", ExtractedKnowledge)
        assert result.document_id == "doc-001"
        assert mock_client.models.generate_content.call_count == 3
        assert sleeps == [1.0, 2.0]

    def test_rate_limit_exhausted_raises_rate_limit_error(self) -> None:
        rate_limit_err = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        mock_client = _make_mock_client([rate_limit_err, rate_limit_err, rate_limit_err])
        sleeps: list[float] = []

        service = GeminiService(
            client=mock_client,
            max_retries=2,
            retry_base_delay=1.5,
            retry_max_delay=2.0,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        with pytest.raises(GeminiRateLimitError) as exc_info:
            service.generate_json("Extract knowledge.", ExtractedKnowledge)

        assert exc_info.value.status_code == 429
        assert mock_client.models.generate_content.call_count == 3
        assert sleeps == [1.5, 2.0]  # capped at retry_max_delay=2.0

    def test_timeout_retries_and_raises_timeout_error_when_exhausted(self) -> None:
        mock_client = _make_mock_client(
            [httpx2.ReadTimeout("timed out"), TimeoutError("socket timeout")]
        )
        sleeps: list[float] = []

        service = GeminiService(
            client=mock_client,
            max_retries=1,
            retry_base_delay=0.5,
            retry_max_delay=2.0,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        with pytest.raises(GeminiTimeoutError):
            service.generate_json("Extract knowledge.", ExtractedKnowledge)

        assert mock_client.models.generate_content.call_count == 2
        assert sleeps == [0.5]

    def test_server_error_retries_and_recovers(self) -> None:
        server_err = genai_errors.ServerError(
            503,
            {"error": {"code": 503, "message": "Service unavailable", "status": "UNAVAILABLE"}},
        )
        valid_resp = SimpleNamespace(text=json.dumps(_sample_extracted_knowledge_dict()))
        mock_client = _make_mock_client([server_err, valid_resp])
        sleeps: list[float] = []

        service = GeminiService(
            client=mock_client,
            max_retries=2,
            retry_base_delay=0.25,
            retry_max_delay=2.0,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        result = service.generate_json("Extract knowledge.", ExtractedKnowledge)
        assert result.document_id == "doc-001"
        assert sleeps == [0.25]

    def test_non_retryable_client_error_fails_immediately(self) -> None:
        bad_request_err = genai_errors.ClientError(
            400,
            {"error": {"code": 400, "message": "Invalid argument", "status": "INVALID_ARGUMENT"}},
        )
        mock_client = _make_mock_client([bad_request_err])
        sleeps: list[float] = []

        service = GeminiService(
            client=mock_client,
            max_retries=3,
            sleep_fn=sleeps.append,
            load_env=False,
        )

        with pytest.raises(GeminiAPIError) as exc_info:
            service.generate_json("Extract knowledge.", ExtractedKnowledge)

        assert exc_info.value.status_code == 400
        assert mock_client.models.generate_content.call_count == 1
        assert sleeps == []
