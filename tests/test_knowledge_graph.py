"""Independent NetworkX knowledge graph validation tests (Step 2 Testing)."""

from __future__ import annotations

from pathlib import Path

from knowledge.graph.graph_builder import KnowledgeGraphBuilder
from knowledge.graph.graph_exporter import GraphExporter
from knowledge.graph.graph_store import GraphStore
from knowledge.okf.knowledge_builder import KnowledgeBuilder
from knowledge.okf.schema import Document, DocumentChunk, Member2ExtractionOutput


def _build_fraud_graph_bundle(document_set_id: str = "set_fraud_kg_2026"):
    """Create 3 fraud detection papers, 6 concepts, 3 findings, and typed relationships."""
    documents = [
        Document(
            document_id="fraud_p1",
            document_set_id=document_set_id,
            file_name="gnn_fraud_2024.pdf",
            title="Heterogeneous GNNs for Credit Card Fraud Rings",
            authors=["L. Chen", "M. Patel"],
            year=2024,
            chunks=[
                DocumentChunk(
                    document_id="fraud_p1",
                    document_set_id=document_set_id,
                    chunk_id="fp1_c1",
                    text="Device fingerprint graphs expose organized credit card fraud rings.",
                    page_number=2,
                    file_name="gnn_fraud_2024.pdf",
                    section="1. Introduction",
                ),
                DocumentChunk(
                    document_id="fraud_p1",
                    document_set_id=document_set_id,
                    chunk_id="fp1_c2",
                    text="Heterogeneous Graph Attention improves fraud F1-score by 11.4% over XGBoost.",
                    page_number=6,
                    file_name="gnn_fraud_2024.pdf",
                    section="4. Results",
                ),
            ],
        ),
        Document(
            document_id="fraud_p2",
            document_set_id=document_set_id,
            file_name="temporal_transformer_2025.pdf",
            title="Low-Latency Temporal Transformers for Payment Fraud",
            authors=["R. Kumar", "S. Alvarez"],
            year=2025,
            chunks=[
                DocumentChunk(
                    document_id="fraud_p2",
                    document_set_id=document_set_id,
                    chunk_id="fp2_c1",
                    text="Temporal Attention models transaction sequences under 14ms p99 latency.",
                    page_number=4,
                    file_name="temporal_transformer_2025.pdf",
                    section="3. Architecture",
                ),
                DocumentChunk(
                    document_id="fraud_p2",
                    document_set_id=document_set_id,
                    chunk_id="fp2_c2",
                    text="Velocity features capture rapid account-takeover bursts before settlement.",
                    page_number=7,
                    file_name="temporal_transformer_2025.pdf",
                    section="5. Evaluation",
                ),
            ],
        ),
        Document(
            document_id="fraud_p3",
            document_set_id=document_set_id,
            file_name="xai_imbalanced_2025.pdf",
            title="Explainable Cost-Sensitive Learning for Payment Fraud",
            authors=["C. Okafor", "H. Weber"],
            year=2025,
            chunks=[
                DocumentChunk(
                    document_id="fraud_p3",
                    document_set_id=document_set_id,
                    chunk_id="fp3_c1",
                    text="Focal Loss mitigates extreme class imbalance below 0.2% fraud prevalence.",
                    page_number=3,
                    file_name="xai_imbalanced_2025.pdf",
                    section="2. Methodology",
                ),
                DocumentChunk(
                    document_id="fraud_p3",
                    document_set_id=document_set_id,
                    chunk_id="fp3_c2",
                    text="SHAP Feature Attributions reduce analyst false-positive review time by 34%.",
                    page_number=9,
                    file_name="xai_imbalanced_2025.pdf",
                    section="5. Analyst Study",
                ),
            ],
        ),
    ]

    extractions = [
        Member2ExtractionOutput(
            document_id="fraud_p1",
            concepts=[
                {"name": "Device Fingerprint Graph", "evidence_references": ["fp1_c1"]},
                {"name": "Heterogeneous Graph Attention", "evidence_references": ["fp1_c2"]},
            ],
            findings=[
                {"name": "11.4% F1 Gain Over XGBoost", "evidence_references": ["fp1_c2"]},
            ],
            relationships=[
                {
                    "source": "Heterogeneous Graph Attention",
                    "target": "Device Fingerprint Graph",
                    "relationship_type": "OPERATES_ON",
                    "evidence_references": ["fp1_c1", "fp1_c2"],
                },
                {
                    "source": "Heterogeneous Graph Attention",
                    "target": "11.4% F1 Gain Over XGBoost",
                    "relationship_type": "ACHIEVES",
                    "evidence_references": ["fp1_c2"],
                },
            ],
        ),
        Member2ExtractionOutput(
            document_id="fraud_p2",
            concepts=[
                {"name": "Temporal Attention", "evidence_references": ["fp2_c1"]},
                {"name": "Transaction Velocity Features", "evidence_references": ["fp2_c2"]},
            ],
            findings=[
                {"name": "14ms p99 Inference Latency", "evidence_references": ["fp2_c1"]},
            ],
            relationships=[
                {
                    "source": "Temporal Attention",
                    "target": "Transaction Velocity Features",
                    "relationship_type": "LEVERAGES",
                    "evidence_references": ["fp2_c1", "fp2_c2"],
                },
                {
                    "source": "Temporal Attention",
                    "target": "14ms p99 Inference Latency",
                    "relationship_type": "ACHIEVES",
                    "evidence_references": ["fp2_c1"],
                },
            ],
        ),
        Member2ExtractionOutput(
            document_id="fraud_p3",
            concepts=[
                {"name": "Focal Loss", "evidence_references": ["fp3_c1"]},
                {"name": "SHAP Feature Attributions", "evidence_references": ["fp3_c2"]},
            ],
            findings=[
                {"name": "34% Faster False-Positive Review", "evidence_references": ["fp3_c2"]},
            ],
            relationships=[
                {
                    "source": "Focal Loss",
                    "target": "SHAP Feature Attributions",
                    "relationship_type": "PAIRED_WITH",
                    "evidence_references": ["fp3_c1", "fp3_c2"],
                },
                {
                    "source": "SHAP Feature Attributions",
                    "target": "34% Faster False-Positive Review",
                    "relationship_type": "PRODUCES",
                    "evidence_references": ["fp3_c2"],
                },
            ],
        ),
    ]

    return KnowledgeBuilder().build_bundle(document_set_id, documents, extractions)


def test_graph_nodes_edges_and_evidence_preservation():
    bundle = _build_fraud_graph_bundle()
    builder = KnowledgeGraphBuilder()
    graph = builder.build_from_bundle(bundle)

    paper_nodes = builder.query_nodes(graph, node_type="paper")
    concept_nodes = builder.query_nodes(graph, node_type="concept")
    finding_nodes = builder.query_nodes(graph, node_type="finding")

    assert len(paper_nodes) == 3
    assert len(concept_nodes) == 6
    assert len(finding_nodes) == 3

    # Verify paper -> entity MENTIONS edges and typed concept/finding edges
    edge_types = {attrs["relationship_type"] for _, _, attrs in graph.edges(data=True)}
    assert {"MENTIONS", "OPERATES_ON", "ACHIEVES", "LEVERAGES", "PAIRED_WITH", "PRODUCES"} <= edge_types

    # Every edge must reference existing source and target nodes
    for src, dst, attrs in graph.edges(data=True):
        assert src in graph.nodes
        assert dst in graph.nodes
        assert attrs.get("document_set_id") == "set_fraud_kg_2026"
        assert len(attrs.get("evidence_references", [])) >= 1
        for ev in attrs["evidence_references"]:
            assert ev["document_id"]
            assert ev["chunk_id"]
            assert ev["page_number"] >= 1
            assert ev["original_passage"]

    # Every concept and finding node preserves source evidence and document references
    for node in [*concept_nodes, *finding_nodes]:
        assert node["document_id"] in {"fraud_p1", "fraud_p2", "fraud_p3"}
        assert node["document_set_id"] == "set_fraud_kg_2026"
        assert len(node["evidence_references"]) >= 1
        ev = node["evidence_references"][0]
        assert ev["document_id"] == node["document_id"]
        assert ev["chunk_id"]
        assert ev["page_number"] >= 1
        assert len(ev["original_passage"]) > 0


def test_duplicate_node_and_edge_handling():
    bundle = _build_fraud_graph_bundle()
    builder = KnowledgeGraphBuilder()

    graph_once = builder.build_from_bundle(bundle)
    node_count = graph_once.number_of_nodes()
    edge_count = graph_once.number_of_edges()

    # Re-building with the same bundle must not duplicate nodes, edges, or evidence_references
    graph_twice = builder.build_from_bundle(bundle, existing_graph=graph_once)
    assert graph_twice.number_of_nodes() == node_count
    assert graph_twice.number_of_edges() == edge_count

    for _, attrs in graph_twice.nodes(data=True):
        ev_ids = [ev["evidence_id"] for ev in attrs.get("evidence_references", [])]
        assert len(ev_ids) == len(set(ev_ids))

    for _, _, attrs in graph_twice.edges(data=True):
        ev_ids = [ev["evidence_id"] for ev in attrs.get("evidence_references", [])]
        assert len(ev_ids) == len(set(ev_ids))


def test_graph_retrieval_by_document_set_and_restart_persistence(tmp_path: Path):
    bundle_a = _build_fraud_graph_bundle("set_fraud_a")
    bundle_b = _build_fraud_graph_bundle("set_fraud_b")
    builder = KnowledgeGraphBuilder()

    graph_a = builder.build_from_bundle(bundle_a)
    graph_b = builder.build_from_bundle(bundle_b)

    store = GraphStore(storage_dir=tmp_path / "graphs")
    store.save("set_fraud_a", graph_a)
    store.save("set_fraud_b", graph_b)

    # Reconstruct a fresh GraphStore (simulating application restart) and bypass cache
    reconstructed_store = GraphStore(storage_dir=tmp_path / "graphs")
    loaded_a = reconstructed_store.load("set_fraud_a", bypass_cache=True)
    loaded_b = reconstructed_store.load("set_fraud_b", bypass_cache=True)

    assert loaded_a.number_of_nodes() == graph_a.number_of_nodes() == 12
    assert loaded_a.number_of_edges() == graph_a.number_of_edges() == 15
    assert loaded_a.graph["document_set_id"] == "set_fraud_a"
    assert loaded_b.graph["document_set_id"] == "set_fraud_b"

    # Missing document_set_id returns empty DiGraph without crashing
    empty_graph = reconstructed_store.load("set_nonexistent", bypass_cache=True)
    assert empty_graph.number_of_nodes() == 0
    assert empty_graph.number_of_edges() == 0


def test_react_flow_export_and_edge_integrity():
    bundle = _build_fraud_graph_bundle()
    graph = KnowledgeGraphBuilder().build_from_bundle(bundle)

    exporter = GraphExporter()
    rf = exporter.to_react_flow(graph, document_set_id="set_fraud_kg_2026")
    rf_repeat = exporter.to_react_flow(graph, document_set_id="set_fraud_kg_2026")

    assert rf == rf_repeat
    assert rf["metadata"]["document_set_id"] == "set_fraud_kg_2026"
    assert rf["metadata"]["node_count"] == 12
    assert rf["metadata"]["edge_count"] == 15

    node_ids = {n["id"] for n in rf["nodes"]}
    for node in rf["nodes"]:
        assert {"id", "type", "position", "data"} <= set(node.keys())
        assert "label" in node["data"]
        assert isinstance(node["position"]["x"], float)
        assert isinstance(node["position"]["y"], float)

    for edge in rf["edges"]:
        assert {"id", "source", "target", "type", "label", "data"} <= set(edge.keys())
        assert edge["source"] in node_ids
        assert edge["target"] in node_ids
        assert len(edge["data"]["evidence_references"]) >= 1

