"""Tests for Qdrant client, collections, and vector store CRUD + retry idempotency."""

from __future__ import annotations

from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput
from knowledge.qdrant.client import get_qdrant_client
from knowledge.qdrant.vector_store import QdrantVectorStore, deterministic_point_id
from rag.embeddings import MockEmbedder, embed_knowledge_bundle


def _sample_bundle():
    docs = [
        Document(
            document_id="doc_a",
            document_set_id="set_1",
            file_name="paper_a.pdf",
            chunks=[
                DocumentChunk(
                    document_id="doc_a",
                    document_set_id="set_1",
                    chunk_id="chunk_a1",
                    text="Graph RAG improves multi-hop reasoning across scientific literature.",
                    page_number=2,
                    file_name="paper_a.pdf",
                    section="Methods",
                )
            ],
        ),
        Document(
            document_id="doc_b",
            document_set_id="set_1",
            file_name="paper_b.pdf",
            chunks=[
                DocumentChunk(
                    document_id="doc_b",
                    document_set_id="set_1",
                    chunk_id="chunk_b1",
                    text="MongoDB stores application metadata and processing status.",
                    page_number=5,
                    file_name="paper_b.pdf",
                    section="Architecture",
                )
            ],
        ),
    ]
    exts = [
        Member2ExtractionOutput(
            document_id="doc_a",
            concepts=[{"name": "Graph RAG", "evidence_references": ["chunk_a1"]}],
        ),
        Member2ExtractionOutput(
            document_id="doc_b",
            concepts=[{"name": "MongoDB Persistence", "evidence_references": ["chunk_b1"]}],
        ),
    ]
    return KnowledgeBuilder().build_bundle("set_1", docs, exts)


def test_qdrant_separate_collections_upsert_idempotency_and_search():
    embedder = MockEmbedder(dimension=768)
    client = get_qdrant_client(in_memory=True)
    store = QdrantVectorStore(client=client, vector_size=768)

    bundle = _sample_bundle()
    chunks, chunk_vecs, entities, entity_vecs = embed_knowledge_bundle(embedder, bundle)

    store.upsert_chunks(chunks, chunk_vecs)
    store.upsert_structured_knowledge(entities, entity_vecs, document_set_id="set_1")

    # Retry upsert should not create duplicate points
    store.upsert_chunks(chunks, chunk_vecs)
    store.upsert_structured_knowledge(entities, entity_vecs, document_set_id="set_1")

    assert store.count_points(store.collections.chunks) == 2
    assert store.count_points(store.collections.structured_knowledge) == 2

    # Search chunks filtered by document_id
    q_vec = embedder.embed_query("Graph RAG multi-hop reasoning")
    hits = store.search_chunks(q_vec, document_id="doc_a", document_set_id="set_1", limit=5)
    assert len(hits) == 1
    assert hits[0].payload["document_id"] == "doc_a"
    assert hits[0].payload["chunk_id"] == "chunk_a1"
    assert hits[0].payload["page_number"] == 2
    assert "Graph RAG" in hits[0].payload["content"]

    # Search structured knowledge filtered by document_set_id
    k_hits = store.search_knowledge(q_vec, document_set_id="set_1", limit=5)
    assert len(k_hits) == 2
    assert k_hits[0].payload["name"] == "Graph RAG"


def test_qdrant_filter_update_and_delete():
    embedder = MockEmbedder(dimension=768)
    client = get_qdrant_client(in_memory=True)
    store = QdrantVectorStore(client=client, vector_size=768)

    bundle = _sample_bundle()
    chunks, chunk_vecs, entities, entity_vecs = embed_knowledge_bundle(embedder, bundle)
    store.upsert_chunks(chunks, chunk_vecs)
    store.upsert_structured_knowledge(entities, entity_vecs, document_set_id="set_1")

    # Filter by document_set_id
    filtered = store.filter_points(store.collections.chunks, document_set_id="set_1")
    assert len(filtered) == 2

    # Update payload
    pid = deterministic_point_id("set_1", "doc_a", "chunk", "chunk_a1")
    store.update_payload(store.collections.chunks, pid, {"section": "Updated Section"})
    updated = store.filter_points(store.collections.chunks, document_id="doc_a")
    assert updated[0].payload["section"] == "Updated Section"

    # Delete by document_id
    store.delete_by_document("doc_a")
    assert store.count_points(store.collections.chunks) == 1
    assert store.count_points(store.collections.structured_knowledge) == 1

