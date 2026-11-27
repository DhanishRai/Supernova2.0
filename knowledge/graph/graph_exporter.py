"""Export NetworkX knowledge graphs to deterministic React Flow format for Member 4."""

from __future__ import annotations

from typing import Any

import networkx as nx


class GraphExporter:
    """Exports NetworkX DiGraphs into React Flow JSON with deterministic positions."""

    def to_react_flow(
        self,
        graph: nx.DiGraph,
        document_set_id: str = "",
        scale_x: float = 900.0,
        scale_y: float = 600.0,
    ) -> dict[str, Any]:
        """Convert a NetworkX DiGraph into React Flow nodes, edges, and metadata."""
        resolved_set_id = document_set_id or str(graph.graph.get("document_set_id", ""))
        if graph.number_of_nodes() == 0:
            return {
                "nodes": [],
                "edges": [],
                "metadata": {
                    "document_set_id": resolved_set_id,
                    "node_count": 0,
                    "edge_count": 0,
                },
            }

        ordered_nodes = sorted(graph.nodes())
        subgraph = graph.subgraph(ordered_nodes)
        positions = nx.spring_layout(subgraph, seed=42)

        rf_nodes: list[dict[str, Any]] = []
        for node_id in ordered_nodes:
            attrs = dict(graph.nodes[node_id])
            pos = positions.get(node_id, (0.0, 0.0))
            node_type = str(attrs.get("node_type", "concept"))
            rf_nodes.append(
                {
                    "id": str(node_id),
                    "type": node_type,
                    "position": {
                        "x": round(float(pos[0]) * scale_x, 2),
                        "y": round(float(pos[1]) * scale_y, 2),
                    },
                    "data": {
                        "label": str(attrs.get("label", node_id)),
                        "node_type": node_type,
                        "description": str(attrs.get("description", "")),
                        "confidence": float(attrs.get("confidence", 1.0)),
                        "document_id": str(attrs.get("document_id", "")),
                        "document_set_id": str(attrs.get("document_set_id", resolved_set_id)),
                        "evidence_references": list(attrs.get("evidence_references", [])),
                    },
                }
            )

        rf_edges: list[dict[str, Any]] = []
        ordered_edges = sorted(
            graph.edges(data=True),
            key=lambda e: (str(e[0]), str(e[1])),
        )
        for idx, (source, target, attrs) in enumerate(ordered_edges):
            rel_type = str(attrs.get("relationship_type", "RELATED_TO"))
            edge_id = str(attrs.get("id") or f"edge_{idx}_{source}_{target}")
            rf_edges.append(
                {
                    "id": edge_id,
                    "source": str(source),
                    "target": str(target),
                    "type": "smoothstep",
                    "label": rel_type,
                    "data": {
                        "relationship_type": rel_type,
                        "description": str(attrs.get("description", "")),
                        "weight": float(attrs.get("weight", 1.0)),
                        "document_id": str(attrs.get("document_id", "")),
                        "evidence_references": list(attrs.get("evidence_references", [])),
                    },
                }
            )

        return {
            "nodes": rf_nodes,
            "edges": rf_edges,
            "metadata": {
                "document_set_id": resolved_set_id,
                "node_count": len(rf_nodes),
                "edge_count": len(rf_edges),
            },
        }

