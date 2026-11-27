"""Tests for GeminiEmbedder (mocked client), MockEmbedder, and dimension validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput
from rag.embeddings import (
    EmbeddingError,
    GeminiEmbedder,
    MockEmbedder,
    embed_document_chunks,
    embed_knowledge_bundle,
    get_embedder,
    validate_vectors,
)


def test_mock_embedder_chunks_and_bundle():
    embedder = MockEmbedder(dimension=768)
    doc = Document(
        document_id="doc_1",
        document_set_id="set_1",
        file_name="paper.pdf",
        chunks=[
            DocumentChunk(
                document_id="doc_1",
                document_set_id="set_1",
                chunk_id="c1",
                text="Qdrant stores semantic vectors for research chunks.",
                page_number=1,
                file_name="paper.pdf",
            )
        ],
    )
    ext = Member2ExtractionOutput(
        document_id="doc_1",
        concepts=[{"name": "Qdrant Vector Store", "evidence_references": ["c1"]}],
        findings=[{"name": "Fast Retrieval", "evidence_references": ["c1"]}],
    )
    bundle = KnowledgeBuilder().build_bundle("set_1", [doc], [ext])

    chunks, chunk_vecs, entities, entity_vecs = embed_knowledge_bundle(embedder, bundle)
    assert len(chunks) == 1
    assert len(chunk_vecs) == 1
    assert len(chunk_vecs[0]) == 768
    assert len(entities) == 2
    assert len(entity_vecs) == 2
    assert len(entity_vecs[0]) == 768


def test_validate_vectors_rejects_wrong_dimension():
    with pytest.raises(EmbeddingError, match="expected 768"):
        validate_vectors([[0.1, 0.2, 0.3]], expected_dim=768)


def test_gemini_embedder_retries_on_rate_limit_and_validates_dim():
    calls = {"count": 0}

    class _FakeModels:
        def embed_content(self, model: str, contents: list[str]):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1] * 4) for _ in contents]
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    sleeps: list[float] = []
    embedder = GeminiEmbedder(
        api_key="fake-key-for-unit-test",
        model="text-embedding-004",
        dimension=4,
        max_retries=3,
        backoff_seconds=0.5,
        client=fake_client,
        sleep_fn=sleeps.append,
    )

    vecs = embedder.embed_texts(["hello", "world"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 4
    assert calls["count"] == 2
    assert sleeps == [0.5]


def test_gemini_embedder_fails_on_dimension_mismatch():
    class _BadDimModels:
        def embed_content(self, model: str, contents: list[str]):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

    embedder = GeminiEmbedder(
        api_key="fake-key",
        dimension=768,
        client=SimpleNamespace(models=_BadDimModels()),
    )
    with pytest.raises(EmbeddingError, match="dimension 2, expected 768"):
        embed_document_chunks(
            embedder,
            [
                DocumentChunk(
                    document_id="d1",
                    document_set_id="s1",
                    chunk_id="c1",
                    text="Test",
                    page_number=1,
                    file_name="a.pdf",
                )
            ],
        )


def test_get_embedder_defaults_to_mock_when_key_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    embedder = get_embedder()
    assert isinstance(embedder, MockEmbedder)

