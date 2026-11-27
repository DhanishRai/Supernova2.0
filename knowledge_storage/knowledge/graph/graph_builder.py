"""NetworkX knowledge graph builder and query helpers reusing Step 1 OKF schemas."""

from __future__ import annotations

import logging
from typing import Any, Optional

import networkx as nx

from knowledge.okf.schema import (
    Document,
    EvidenceReference,
    KnowledgeRelationship,
    UnifiedKnowledgeBundle,
    _BaseKnowledgeEntity,
)

logger = logging.getLogger(__name__)


def _serialize_evidence(refs: list[EvidenceReference]) -> list[dict[str, Any]]:
    return [ref.model_dump(mode="json") for ref in refs]


def _merge_evidence(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for item in [*existing, *incoming]:
        eid = str(item.get("evidence_id") or f"{item.get('document_id')}:{item.get('chunk_id')}")
        if eid not in by_id:
            by_id[eid] = item
    return list(by_id.values())


class KnowledgeGraphBuilder:
    """Builds, merges, and queries NetworkX DiGraphs from UnifiedKnowledgeBundle."""

    def build_from_bundle(
        self,
        bundle: UnifiedKnowledgeBundle,
        existing_graph: Optional[nx.DiGraph] = None,
    ) -> nx.DiGraph:
        """Build or incrementally update a NetworkX DiGraph from a UnifiedKnowledgeBundle."""
        graph = existing_graph.copy() if existing_graph is not None else nx.DiGraph()
        doc_set_id = bundle.document_set_id
        graph.graph["document_set_id"] = doc_set_id

        for doc in bundle.documents:
            self._upsert_paper_node(graph, doc, doc_set_id)

        for entity in bundle.all_entities():
            self._upsert_entity_node(graph, entity, doc_set_id)
            paper_node_id = self.paper_node_id(entity.document_id)
            if paper_node_id in graph:
                self._upsert_edge(
                    graph=graph,
                    source_id=paper_node_id,
                    target_id=entity.id,
                    relationship_type="MENTIONS",
                    description=f"Paper '{entity.document_id}' contains {entity.entity_type} '{entity.name}'.",
                    weight=1.0,
                    document_id=entity.document_id,
                    document_set_id=doc_set_id,
                    evidence_refs=_serialize_evidence(entity.evidence_references),
                    relationship_id=f"rel_paper_{entity.document_id}_{entity.id}",
                )

        for rel in bundle.relationships:
            self._upsert_relationship(graph, rel, doc_set_id)

        logger.info(
            "Built graph for document_set_id='%s': %d nodes, %d edges.",
            doc_set_id,
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
        return graph

    @staticmethod
    def paper_node_id(document_id: str) -> str:
        """Return canonical graph node ID for a research paper."""
        return f"paper:{document_id}"

    def _upsert_paper_node(
        self,
        graph: nx.DiGraph,
        doc: Document,
        doc_set_id: str,
    ) -> None:
        node_id = self.paper_node_id(doc.document_id)
        existing = dict(graph.nodes[node_id]) if node_id in graph else {}
        doc_sets = sorted(set(existing.get("document_set_ids", [])) | {doc_set_id})
        graph.add_node(
            node_id,
            id=node_id,
            node_type="paper",
            label=doc.title or doc.file_name,
            document_id=doc.document_id,
            document_set_id=doc_set_id,
            document_set_ids=doc_sets,
            file_name=doc.file_name,
            title=doc.title or doc.file_name,
            authors=list(doc.authors),
            year=doc.year,
            evidence_references=existing.get("evidence_references", []),
        )

    @staticmethod
    def _upsert_entity_node(
        graph: nx.DiGraph,
        entity: _BaseKnowledgeEntity,
        doc_set_id: str,
    ) -> None:
        existing = dict(graph.nodes[entity.id]) if entity.id in graph else {}
        merged_evidence = _merge_evidence(
            existing.get("evidence_references", []),
            _serialize_evidence(entity.evidence_references),
        )
        doc_ids = sorted(set(existing.get("document_ids", [])) | {entity.document_id})
        doc_sets = sorted(set(existing.get("document_set_ids", [])) | {doc_set_id})

        graph.add_node(
            entity.id,
            id=entity.id,
            node_type=entity.entity_type,
            label=entity.name,
            description=entity.description,
            confidence=max(float(existing.get("confidence", 0.0)), entity.confidence),
            document_id=entity.document_id,
            document_ids=doc_ids,
            document_set_id=doc_set_id,
            document_set_ids=doc_sets,
            evidence_references=merged_evidence,
        )

    def _upsert_relationship(
        self,
        graph: nx.DiGraph,
        rel: KnowledgeRelationship,
        doc_set_id: str,
    ) -> None:
        for endpoint in (rel.source_id, rel.target_id):
            if endpoint not in graph:
                graph.add_node(
                    endpoint,
                    id=endpoint,
                    node_type="concept",
                    label=endpoint,
                    description="",
                    confidence=1.0,
                    document_id=rel.document_id or "",
                    document_ids=[rel.document_id] if rel.document_id else [],
                    document_set_id=doc_set_id,
                    document_set_ids=[doc_set_id],
                    evidence_references=[],
                )

        self._upsert_edge(
            graph=graph,
            source_id=rel.source_id,
            target_id=rel.target_id,
            relationship_type=rel.relationship_type,
            description=rel.description or "",
            weight=rel.weight,
            document_id=rel.document_id or "",
            document_set_id=doc_set_id,
            evidence_refs=_serialize_evidence(rel.evidence_references),
            relationship_id=rel.id,
        )

    @staticmethod
    def _upsert_edge(
        graph: nx.DiGraph,
        source_id: str,
        target_id: str,
        relationship_type: str,
        description: str,
        weight: float,
        document_id: str,
        document_set_id: str,
        evidence_refs: list[dict[str, Any]],
        relationship_id: str,
    ) -> None:
        existing = dict(graph.edges[source_id, target_id]) if graph.has_edge(source_id, target_id) else {}
        merged_evidence = _merge_evidence(existing.get("evidence_references", []), evidence_refs)
        graph.add_edge(
            source_id,
            target_id,
            id=existing.get("id") or relationship_id,
            relationship_type=relationship_type,
            description=description or existing.get("description", ""),
            weight=max(float(existing.get("weight", 0.0)), weight),
            document_id=document_id or existing.get("document_id", ""),
            document_set_id=document_set_id,
            evidence_references=merged_evidence,
        )

    @staticmethod
    def query_nodes(
        graph: nx.DiGraph,
        node_type: Optional[str] = None,
        document_id: Optional[str] = None,
        name_contains: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Query graph nodes by type, document_id, or case-insensitive label substring."""
        results: list[dict[str, Any]] = []
        needle = name_contains.lower().strip() if name_contains else None
        for node_id in sorted(graph.nodes()):
            attrs = dict(graph.nodes[node_id])
            if node_type and attrs.get("node_type") != node_type:
                continue
            if document_id:
                doc_ids = set(attrs.get("document_ids", []))
                if attrs.get("document_id") != document_id and document_id not in doc_ids:
                    continue
            if needle and needle not in str(attrs.get("label", "")).lower():
                continue
            results.append({"id": node_id, **attrs})
        return results

    @staticmethod
    def query_neighbors(
        graph: nx.DiGraph,
        node_id: str,
        hops: int = 1,
        relationship_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return k-hop neighborhood nodes and edges around a node_id."""
        if node_id not in graph:
            return {"nodes": [], "edges": []}

        visited: set[str] = {node_id}
        frontier: set[str] = {node_id}
        undirected = graph.to_undirected(as_view=True)

        for _ in range(max(0, hops)):
            next_frontier: set[str] = set()
            for nid in frontier:
                for neighbor in undirected.neighbors(nid):
                    if relationship_type:
                        fwd = graph.has_edge(nid, neighbor) and graph.edges[nid, neighbor].get("relationship_type") == relationship_type
                        rev = graph.has_edge(neighbor, nid) and graph.edges[neighbor, nid].get("relationship_type") == relationship_type
                        if not (fwd or rev):
                            continue
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break

        nodes = [{"id": nid, **dict(graph.nodes[nid])} for nid in sorted(visited)]
        edges = [
            {"source": src, "target": dst, **dict(attrs)}
            for src, dst, attrs in sorted(graph.edges(data=True), key=lambda e: (str(e[0]), str(e[1])))
            if src in visited and dst in visited
            and (not relationship_type or attrs.get("relationship_type") == relationship_type)
        ]
        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def get_subgraph_for_document(graph: nx.DiGraph, document_id: str) -> nx.DiGraph:
        """Extract a subgraph containing all nodes associated with a document_id."""
        matching_nodes = [
            nid
            for nid, attrs in graph.nodes(data=True)
            if attrs.get("document_id") == document_id or document_id in attrs.get("document_ids", [])
        ]
        return graph.subgraph(matching_nodes).copy()

