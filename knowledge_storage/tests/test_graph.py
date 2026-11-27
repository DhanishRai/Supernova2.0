"""Tests for NetworkX graph construction, duplicate handling, querying, persistence, and React Flow export."""

from __future__ import annotations

from pathlib import Path

import mongomock

from knowledge.graph.graph_builder import KnowledgeGraphBuilder
from knowledge.graph.graph_exporter import GraphExporter
from knowledge.graph.graph_store import GraphStore
from knowledge.mongo.repositories import GraphSnapshotRepository
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput


def _build_two_paper_bundle():
    docs = [
        Document(
            document_id="doc_1",
            document_set_id="set_graph",
            file_name="paper1.pdf",
            title="Graph RAG Foundations",
            authors=["A. Smith"],
            year=2025,
            chunks=[
                DocumentChunk(
                    document_id="doc_1",
                    document_set_id="set_graph",
                    chunk_id="c1",
                    text="Graph RAG combines dense vectors with knowledge graphs.",
                    page_number=1,
                    file_name="paper1.pdf",
                    section="Intro",
                )
            ],
        ),
        Document(
            document_id="doc_2",
            document_set_id="set_graph",
            file_name="paper2.pdf",
            title="Citation Verification",
            authors=["B. Lee"],
            year=2026,
            chunks=[
                DocumentChunk(
                    document_id="doc_2",
                    document_set_id="set_graph",
                    chunk_id="c2",
                    text="Grounded graphs reduce unsupported hallucinations.",
                    page_number=2,
                    file_name="paper2.pdf",
                    section="Results",
                )
            ],
        ),
    ]
    exts = [
        Member2ExtractionOutput(
            document_id="doc_1",
            concepts=[{"name": "Graph RAG", "evidence_references": ["c1"]}],
            findings=[{"name": "Multi-hop Gain", "evidence_references": ["c1"]}],
            relationships=[
                {
                    "source": "Graph RAG",
                    "target": "Multi-hop Gain",
                    "relationship_type": "PRODUCES",
                    "evidence_references": ["c1"],
                }
            ],
        ),
        Member2ExtractionOutput(
            document_id="doc_2",
            concepts=[{"name": "Citation Verification", "evidence_references": ["c2"]}],
            findings=[{"name": "Lower Hallucination", "evidence_references": ["c2"]}],
            relationships=[
                {
                    "source": "Citation Verification",
                    "target": "Lower Hallucination",
                    "relationship_type": "ACHIEVES",
                    "evidence_references": ["c2"],
                }
            ],
        ),
    ]
    return KnowledgeBuilder().build_bundle("set_graph", docs, exts)


def test_graph_construction_duplicate_handling_and_querying():
    bundle = _build_two_paper_bundle()
    builder = KnowledgeGraphBuilder()

    graph = builder.build_from_bundle(bundle)
    initial_nodes = graph.number_of_nodes()
    initial_edges = graph.number_of_edges()

    # Re-ingesting the same bundle must not duplicate nodes, edges, or evidence_references
    graph_retry = builder.build_from_bundle(bundle, existing_graph=graph)
    assert graph_retry.number_of_nodes() == initial_nodes
    assert graph_retry.number_of_edges() == initial_edges

    # Paper, concept, and finding nodes all exist with preserved evidence
    paper_nodes = builder.query_nodes(graph_retry, node_type="paper")
    concept_nodes = builder.query_nodes(graph_retry, node_type="concept")
    finding_nodes = builder.query_nodes(graph_retry, node_type="finding")
    assert len(paper_nodes) == 2
    assert len(concept_nodes) == 2
    assert len(finding_nodes) == 2
    assert len(concept_nodes[0]["evidence_references"]) == 1

    # Query neighbors and document subgraph
    graph_rag_node = builder.query_nodes(graph_retry, name_contains="Graph RAG")[0]
    neighborhood = builder.query_neighbors(graph_retry, graph_rag_node["id"], hops=1)
    assert len(neighborhood["nodes"]) >= 2

    doc1_sub = builder.get_subgraph_for_document(graph_retry, "doc_1")
    assert "paper:doc_1" in doc1_sub
    assert "paper:doc_2" not in doc1_sub


def test_graph_persistence_and_reload_after_restart(tmp_path: Path):
    bundle = _build_two_paper_bundle()
    graph = KnowledgeGraphBuilder().build_from_bundle(bundle)

    db = mongomock.MongoClient()["test_graph_db"]
    snapshot_repo = GraphSnapshotRepository(db)
    store = GraphStore(storage_dir=tmp_path / "graphs", snapshot_repo=snapshot_repo)

    snapshot = store.save("set_graph", graph)
    assert snapshot.node_count == graph.number_of_nodes()
    assert snapshot.edge_count == graph.number_of_edges()

    # Simulate application restart with a fresh GraphStore instance
    restarted_store = GraphStore(storage_dir=tmp_path / "graphs", snapshot_repo=snapshot_repo)
    loaded = restarted_store.load("set_graph")
    assert loaded.number_of_nodes() == graph.number_of_nodes()
    assert loaded.number_of_edges() == graph.number_of_edges()


def test_react_flow_export_format_and_determinism():
    bundle = _build_two_paper_bundle()
    graph = KnowledgeGraphBuilder().build_from_bundle(bundle)

    exporter = GraphExporter()
    rf1 = exporter.to_react_flow(graph, document_set_id="set_graph")
    rf2 = exporter.to_react_flow(graph, document_set_id="set_graph")

    assert rf1 == rf2
    assert rf1["metadata"]["node_count"] == graph.number_of_nodes()
    assert rf1["metadata"]["edge_count"] == graph.number_of_edges()

    for node in rf1["nodes"]:
        assert {"id", "type", "position", "data"} <= set(node.keys())
        assert "label" in node["data"]
        assert "x" in node["position"] and "y" in node["position"]

    for edge in rf1["edges"]:
        assert {"id", "source", "target", "type", "label"} <= set(edge.keys())

